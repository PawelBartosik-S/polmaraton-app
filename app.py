import streamlit as st
import pandas as pd
import joblib
import os
import json
from dotenv import load_dotenv

# Importujemy standardowego klienta OpenAI (nie wrapper Langfuse)
from openai import OpenAI

# Importujemy Langfuse, ale obsłużymy go bezpiecznie
try:
    from langfuse import Langfuse
    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False

# 1. Ładowanie konfiguracji
load_dotenv()

# Sprawdzenie klucza OpenAI (Kluczowe dla działania aplikacji)
if not os.getenv("OPENAI_API_KEY"):
    st.error("❌ Brakuje klucza OPENAI_API_KEY w pliku .env")
    st.stop()

# Inicjalizacja klienta OpenAI
client = OpenAI()

# Próba inicjalizacji Langfuse (globalnie)
langfuse_client = None
if LANGFUSE_AVAILABLE:
    try:
        # Langfuse pobierze klucze z .env automatycznie
        langfuse_client = Langfuse()
    except Exception as e:
        print(f"Ostrzeżenie: Nie udało się zainicjować Langfuse: {e}")

# 2. Funkcja ładowania modelu (lokalnie)
@st.cache_resource
def load_local_model():
    filename = 'local_model.joblib'
    if os.path.exists(filename):
        return joblib.load(filename)
    else:
        return None

# 3. Logika LLM (Fail-Safe)
def extract_data_from_text(text, session_id):
    """
    Wyciąga dane używając OpenAI.
    Próbuje logować do Langfuse, ale błędy Langfuse NIE zatrzymują aplikacji.
    """
    
    system_message = """
    Jesteś analitykiem sportowym. Przeanalizuj tekst i wyciągnij:
    - Płeć ('M' lub 'K')
    - Wiek (liczba)
    - Czas na 5 km (przelicz na minuty, np. '20:30' -> 20.5)
    
    Zwróć wynik wyłacznie jako JSON:
    {"plec": "M"|"K"|null, "wiek": int|null, "czas_5km": float|null}
    """
    
    # --- KROK A: Wywołanie OpenAI (To musi się udać) ---
    try:
        completion = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": text}
            ],
            response_format={"type": "json_object"},
            temperature=0
        )
        
        result_content = completion.choices[0].message.content
        result_json = json.loads(result_content)
        
    except Exception as e:
        st.error(f"❌ Błąd komunikacji z OpenAI: {e}")
        return None

    # --- KROK B: Logowanie do Langfuse (Opcjonalne - "Fire and Forget") ---
    # Jeśli to zawiedzie, po prostu wypisze błąd w konsoli (nie w aplikacji) i pójdzie dalej.
    if langfuse_client:
        try:
            # Tworzymy ślad
            trace = langfuse_client.trace(
                name="runner-data-extraction",
                session_id=session_id,
                input=text
            )
            # Dodajemy generację (logujemy, że OpenAI odpowiedziało)
            trace.generation(
                name="gpt-extraction",
                model="gpt-3.5-turbo",
                input=[{"role": "system", "content": system_message}, {"role": "user", "content": text}],
                output=result_json
            )
        except Exception as lf_e:
            print(f"⚠️ Błąd Langfuse (ignorowany): {lf_e}")
            # Nie używamy st.error, żeby nie straszyć użytkownika

    # Zwracamy wynik z OpenAI niezależnie od tego, czy Langfuse zadziałał
    return result_json

# 4. Interfejs (Frontend)
def main():
    st.set_page_config(page_title="Półmaraton Wrocławski", layout="centered")
    
    st.title("🏃 Półmaraton Wrocławski - Kalkulator")
    st.markdown("Sprawdź swój szacowany czas")

    # Ładowanie modelu ML
    model = load_local_model()
    if not model:
        st.error("⚠️ Brak modelu 'local_model.joblib'. Uruchom notebook pipeline.ipynb.")
        st.stop()

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = f"user-{pd.Timestamp.now().strftime('%Y%m%d%H%M%S')}"

    user_input = st.text_area(
        "Opowiedz o sobie:", 
        placeholder="Np. Jestem facetem, mam 30 lat, biegam 5km w 22 minuty.",
        height=100
    )

    if st.button("Oblicz czas 🚀"):
        if not user_input:
            st.warning("Wpisz coś.")
            return

        with st.spinner("Analiza danych..."):
            data = extract_data_from_text(user_input, st.session_state["session_id"])

        if data:
            col1, col2, col3 = st.columns(3)
            col1.metric("Płeć", data.get('plec') or "-")
            col2.metric("Wiek", data.get('wiek') or "-")
            col3.metric("Czas 5km", data.get('czas_5km') or "-")

            # Walidacja danych
            missing = []
            if not data.get('plec'): missing.append("Płeć")
            if not data.get('wiek'): missing.append("Wiek")
            if not data.get('czas_5km'): missing.append("Czas na 5km")

            if missing:
                st.warning(f"🤖 AI zrozumiało tekst, ale brakuje danych: {', '.join(missing)}. Spróbuj opisać dokładniej.")
            else:
                try:
                    # Predykcja ML
                    input_df = pd.DataFrame([{
                        'Płeć': data['plec'],
                        'Wiek': data['wiek'],
                        '5km_min': float(data['czas_5km'])
                    }])

                    prediction = model.predict(input_df)[0]

                    h = int(prediction // 60)
                    m = int(prediction % 60)
                    s = int((prediction * 60) % 60)

                    st.success(f"🏁 Szacowany czas na mecie: **{h}h {m}m {s}s**")
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"Błąd modelu ML: {e}")

if __name__ == "__main__":
    main()