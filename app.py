import streamlit as st
import pandas as pd
from joblib import load
import os
from langfuse.openai import OpenAI as LangfuseOpenAI
from dotenv import load_dotenv

# Wczytanie kluczy z .env
load_dotenv()

client = LangfuseOpenAI(
    api_key=os.environ.get("OPENAI_API_KEY")
)

@st.cache_resource
def load_my_model():
    return load('local_model.joblib')

model = load_my_model()

st.title("🏃‍♂️ Kalkulator półmaratonu i trener AI (2025)")
st.write("Wpisz swoje dane naturalnie, np.: 'Jestem kobietą, mam 28 lat i biegam 5km w 26 minut'.")

# Pole tekstowe zgodnie z Twoją prośbą
user_input = st.text_area("Opisz siebie:", placeholder="Płeć, wiek, czas na 5km...")

if st.button("Analizuj i oblicz"):
    if not user_input:
        st.warning("Proszę wpisać jakiekolwiek dane.")
    else:
        with st.spinner('AI przetwarza Twój opis...'):
            try:
                
                # 1. Wyciąganie danych za pomocą GPT-5-mini
                extraction_prompt = f"""
                Z poniższego opisu wyciągnij dane tylko dla PIERWSZEJ wymienionej osoby.
                Zwróć TYLKO format CSV: plec(M/K), wiek(liczba), czas_5km_minuty(liczba).
                WAŻNE: Jeśli czas ma sekundy, zamień je na ułamek minuty (np. 15s = 0.25 min).
                Jeśli czas jest w godzinach, przelicz na minuty.
                Opis: {user_input}
                """
                
                response = client.chat.completions.create(
                    model="gpt-5-mini",
                    messages=[{"role": "system", "content": "Jesteś parserem CSV. Zwracasz tylko 3 wartości oddzielone przecinkiem."},
                              {"role": "user", "content": extraction_prompt}]
                )
                
                # --- WZMOCNIONE CZYSZCZENIE (Sanitizer) ---
                raw_output = response.choices[0].message.content.strip()
                clean_output = raw_output.replace(';', ',').replace('\n', ',').replace(' ', '')
                parts = [p for p in clean_output.split(',') if p]

                try:
                    # 1. Zabezpieczenie przed brakiem danych (np. "nie biegam")
                    if len(parts) < 3:
                        st.error("⚠️ AI nie mogło odnaleźć wszystkich danych (płeć, wiek i czas). Spróbuj napisać np. 'Mam 40 lat i biegam 5km w 25 min'.")
                        st.stop()

                    # 2. Przypisanie danych
                    plec_raw = parts[0].upper()[0] 
                    wiek = float(parts[1])
                    czas_5km = float(parts[2])

                    # 3. Zabezpieczenie przed zerowym czasem
                    if czas_5km <= 0:
                        st.error("⚠️ Nie podano czasu biegu. Model potrzebuje Twojego wyniku na 5 km.")
                        st.stop()

                except (ValueError, IndexError):
                    st.error("⚠️ Problem z formatowaniem danych. Wpisz dane w prostszy sposób.")
                    st.stop()
                

                # --- 2. WALIDACJA (Teraz używa tylko czas_5km) ---
                if wiek > 100:
                    st.balloons()
                    st.warning("🦖 **Niesamowity wynik!** Gratulujemy długowieczności, ale nasz model trenował z biegaczami do 100 lat.")
                    st.stop()

                bledy = []
                if wiek < 10:
                    bledy.append("Podany wiek jest za niski (min. 10 lat).")
                if czas_5km < 12.5:
                    bledy.append("Ten czas na 5 km wygląda na rekord świata! Podaj realny czas (powyżej 12:30).")
                if czas_5km > 180:
                    bledy.append("Podany czas (powyżej 3h) sugeruje spacer. Model działa do 180 min.")

               # ... (wyżej jest przypisanie plec_raw, wiek, czas_5km)

                if bledy:
                    with st.expander("⚠️ Napraw kilka szczegółów:", expanded=True):
                        for b in bledy:
                            st.write(f"- {b}")
                    st.stop()

                # POWIADOMIENIE O SUKCESIE
                st.toast(f"✅ Rozpoznano: {plec_raw}, {int(wiek)} lat, {czas_5km} min", icon='🏃‍♂️')

                # --- 3. PREDYKCJA ML (Dla zwycięskiego modelu GradientBoosting) ---
                tempo_5km = czas_5km / 5.0
                riegel_hint = czas_5km * 4.6

                dane_ml = pd.DataFrame({
                    'Płeć': [plec_raw],
                    'Wiek': [float(wiek)],
                    '5km_min': [float(czas_5km)],
                    'tempo_5km': [float(tempo_5km)],
                    'riegel_hint': [float(riegel_hint)]
                })
                
                prediction = model.predict(dane_ml)[0]
                
                # Bezpiecznik fizyczny
                if prediction < (czas_5km * 4.1):
                    prediction = czas_5km * 4.1

                godziny = int(prediction // 60)
                minuty = int(prediction % 60)
                sekundy = int((prediction * 60) % 60)
                
                st.success(f"🏃 Przewidywany czas w półmaratonie: {godziny}h {minuty}min {sekundy}s")

                # DODATEK: Obliczenie tempa biegu
                tempo_maraton_min_km = prediction / 21.0975
                t_min = int(tempo_maraton_min_km)
                t_sek = int((tempo_maraton_min_km - t_min) * 60)
                st.write(f"⏱️ Średnie tempo: **{t_min}:{t_sek:02d} min/km**")

            
                # --- 4. KOMENTARZ TRENERA (Poprawka płci) ---
                
                # Tworzymy czytelną nazwę płci dla Trenera
                plec_slowo = "Mężczyzna" if plec_raw == "M" else "Kobieta"

                porada_prompt = f"""
                Jesteś profesjonalnym trenerem biegania. 
                DANE BIEGACZA: 
                - Płeć: {plec_slowo} (używaj formy {plec_slowo} w komentarzu!)
                - Wiek: {wiek} lat
                - Czas na 5km: {czas_5km} min
                - Przewidywany wynik w półmaratonie: {godziny}h {minuty}min
                
                Zadanie:
                Skomentuj ten wynik (czy jest ambitny, realistyczny?) i daj jedną krótką radę treningową. 
                Pamiętaj o dopasowaniu formy gramatycznej do płci: {plec_slowo}.
                """
                completion = client.chat.completions.create(
                    model="gpt-5-mini",
                    messages=[{"role": "user", "content": porada_prompt}]
                )
                st.info(f"💡 Trener AI: {completion.choices[0].message.content}")

            except Exception as e:
                st.error(f"Wystąpił błąd: {e}")
st.markdown("---")
st.caption(" Built with Python, Scikit-learn & GPT-5-mini by Paweł B.| Data source: Półmaraton Wrocławski 2022-2023")
