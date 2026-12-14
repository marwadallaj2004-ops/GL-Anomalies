import streamlit as st
import pandas as pd
from groq import Groq

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(page_title="Atlasia - Détecteur d'anomalies", page_icon="🔍", layout="wide")

# --- STYLE CSS PERSONNALISÉ ---
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; background-color: transparent; border-radius: 4px; padding: 10px 16px; }
    </style>
""", unsafe_allow_html=True)

st.title("🔍 Atlasia : Détecteur d'anomalies")
st.markdown("Solution d'audit interne assistée par IA pour le contrôle de gestion.")

# --- GESTION DE LA CLÉ API ---
try:
    api_key = st.secrets["GROQ_API_KEY"]
except:
    api_key = st.sidebar.text_input("Clé API Groq (gsk_...)", type="password")

# --- INITIALISATION DE LA MEMOIRE ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "anomalies_df" not in st.session_state:
    st.session_state.anomalies_df = None

# --- FONCTION DE DETECTION AVEC PRIORITÉS ---
def detect_anomalies(df, centres=None):
    d = df.copy().reset_index(drop=True)
    d['Posting_Date'] = pd.to_datetime(d['Posting_Date'], errors='coerce')
    d['Document_Date'] = pd.to_datetime(d['Document_Date'], errors='coerce')
    d['Amount'] = pd.to_numeric(d['Amount'], errors='coerce')
    montant = d['Amount']
    auto = d['Posted_By'].astype(str).str.lower().str.startswith('auto.')
    sans_appro = d['Approved_By'].isna() | (d['Approved_By'].astype(str).str.strip() == '')
    delai = (d['Posting_Date'] - d['Document_Date']).dt.days
    res = []

    def signaler(masque, regle, motif, priorite="P2 (À vérifier)"):
        for i in d.index[masque]:
            r = d.loc[i]
            res.append({"Priorité": priorite, "Index": i + 2, "Entry_ID": r['Entry_ID'],
                        "Facture": r['Invoice_No'], "Montant": r['Amount'], "Règle": regle, "Motif": motif})

    P1 = "P1 (Critique)"
    cle = ['Supplier', 'Invoice_No', 'Amount']
    complet = d[cle].notna().all(axis=1)
    doublon = complet & d.duplicated(cle, keep='first')
    signaler(doublon, "01 - Doublon", "Même fournisseur, facture et montant", P1)
    reutilisee = d['Invoice_No'].notna() & d.duplicated('Invoice_No', keep=False) & ~(complet & d.duplicated(cle, keep=False))
    signaler(reutilisee, "02 - Facture réutilisée", "Même numéro, montant ou fournisseur différent")
    signaler((montant >= 50000) & sans_appro & ~auto, "03 - Sans approbation", "50 000 MAD ou plus sans approbateur", P1)

    petits = d[(montant >= 40000) & (montant < 50000) & d['Supplier'].notna() & sans_appro & ~auto]
    fraction = pd.Series(False, index=d.index)
    for _, g in petits.groupby('Supplier'):
        for i, r in g.iterrows():
            proches = g[(g['Posting_Date'] - r['Posting_Date']).abs().dt.days <= 3]
            if len(proches) >= 2 and proches['Amount'].sum() >= 50000:
                fraction[i] = True
    signaler(fraction, "04 - Fractionnement", "Plusieurs factures proches dépassant ensemble le seuil", P1)
    signaler((montant >= 49000) & (montant < 50000) & sans_appro & ~auto, "05 - Juste sous le seuil", "Entre 49 000 et 50 000 MAD sans approbateur")
    signaler(delai < 0, "06 - Date pièce future", "Facture datée après son enregistrement")

    paire = d.groupby(['Account', 'Cost_Centre'])['Entry_ID'].transform('size')
    habituel = d.groupby('Account')['Cost_Centre'].transform(lambda s: s.mode().iloc[0] if not s.mode().empty else None)
    rare = (paire <= 2) & (d['Cost_Centre'] != habituel)
    produit = (d['Product_ID'].notna() & (d['Cost_Centre'] != 'DIRECT')) | (d['Product_ID'].isna() & (d['Cost_Centre'] == 'DIRECT'))
    signaler(rare | produit, "07 - Compte / centre incohérent", "Imputation inhabituelle ou produit incohérent")

    atypique = pd.Series(False, index=d.index)
    for _, g in d[montant > 0].groupby(['Account', 'Cost_Centre']):
        med = g['Amount'].median()
        mad = (g['Amount'] - med).abs().median()
        if len(g) >= 8 and mad > 0:
            z = 0.6745 * (g['Amount'] - med) / mad
            atypique[z.index[(z.abs() > 6) & ((g['Amount'] / med - 1).abs() > 0.5)]] = True
    signaler(atypique, "08 - Montant atypique", "Très éloigné de la médiane du compte et du centre")

    nb = d['Posted_By'].map(d['Posted_By'].value_counts())
    signaler(nb < 0.01 * len(d), "09 - Utilisateur inhabituel", "Moins de 1 % des écritures")
    signaler(delai > 30, "10 - Délai long", "Plus de 30 jours entre facture et saisie")
    signaler(montant < 0, "11 - Montant négatif", "Avoir à justifier", P1)
    signaler(d['Supplier'].isna() & ~auto, "12 - Fournisseur manquant", "Aucun fournisseur")
    signaler(d['Posting_Date'].dt.dayofweek >= 5, "13 - Week-end", "Saisie un samedi ou un dimanche")
    signaler((montant >= 10000) & (montant % 5000 == 0) & ~auto, "14 - Montant rond", "Multiple de 5 000")

    # Contrôles supplémentaires
    signaler(d['Entry_ID'].notna() & d.duplicated('Entry_ID', keep=False), "15 - Entry_ID en double", "Numéro d'écriture utilisé deux fois", P1)
    champs = ['Entry_ID', 'Posting_Date', 'Document_Date', 'Account', 'Cost_Centre', 'Amount', 'Posted_By']
    signaler(d[champs].isna().any(axis=1), "16 - Champ obligatoire vide", "Date, compte, centre, montant ou utilisateur manquant")
    signaler(montant == 0, "17 - Montant nul", "Écriture à zéro")
    auteur = d['Posted_By'].astype(str).str.strip().str.lower()
    approbateur = d['Approved_By'].astype(str).str.split('(').str[0].str.strip().str.lower()
    signaler(~sans_appro & (auteur == approbateur), "18 - Auto-approbation", "La même personne saisit et approuve", P1)
    meme = d['Supplier'].notna() & d.duplicated(['Supplier', 'Amount', 'Document_Date'], keep=False)
    signaler(meme & (d.groupby(['Supplier', 'Amount', 'Document_Date'], dropna=False)['Invoice_No'].transform('nunique') > 1),
             "19 - Doublon déguisé", "Même fournisseur, montant et date, numéros différents")
    if centres:
        signaler(d['Cost_Centre'].notna() & ~d['Cost_Centre'].astype(str).str.strip().isin(centres | {'DIRECT'}),
                 "20 - Centre de coûts inconnu", "Absent de la feuille Cost_Centres")

    out = pd.DataFrame(res)
    return out.sort_values(["Priorité", "Règle"]) if not out.empty else out

# --- INTERFACE PRINCIPALE ---
uploaded_file = st.file_uploader("📂 Déposez le fichier Grand Livre (Excel)", type=["xlsx"])

if uploaded_file is not None:
    try:
        df = pd.read_excel(uploaded_file, sheet_name='General_Ledger')
        
        with st.spinner("L'agent analyse les données..."):
            try:
                cc = pd.read_excel(uploaded_file, sheet_name='Cost_Centres')
                valeurs = {str(v).strip() for v in cc.values.ravel() if pd.notna(v)}
                centres = valeurs if any(v.startswith('CC') for v in valeurs) else None
            except Exception:
                centres = None
            df_anomalies = detect_anomalies(df, centres)
            st.session_state.anomalies_df = df_anomalies
        
        st.success(f"✅ Analyse terminée : {len(df)} lignes traitées.")
        
        # --- CRÉATION DES ONGLETS ---
        tab1, tab2, tab3 = st.tabs(["📈 Vue d'ensemble", "📋 Détail des Anomalies", "💬 Assistant IA"])
        
        with tab1:
            st.subheader("Indicateurs Clés")
            col1, col2, col3 = st.columns(3)
            total_anomalies = len(df_anomalies)
            p1_count = len(df_anomalies[df_anomalies['Priorité'].str.contains("P1")]) if total_anomalies > 0 else 0
            p2_count = len(df_anomalies[df_anomalies['Priorité'].str.contains("P2")]) if total_anomalies > 0 else 0
            
            col1.metric("Total Anomalies", total_anomalies)
            col2.metric("🔴 Alertes Critiques (P1)", p1_count)
            col3.metric("🟠 À vérifier (P2)", p2_count)
            
            if total_anomalies > 0:
                st.subheader("Répartition par type de règle")
                chart_data = df_anomalies['Règle'].value_counts()
                st.bar_chart(chart_data)

        with tab2:
            st.subheader("Liste des écritures suspectes")
            st.dataframe(df_anomalies, use_container_width=True)
            
            csv = df_anomalies.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Télécharger le rapport (CSV)", data=csv, file_name="anomalies.csv", mime="text/csv")

        with tab3:
            st.subheader("Posez vos questions à l'Agent")
            
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
            
            if prompt := st.chat_input("Ex: Résume-moi les anomalies trouvées"):
                if not api_key:
                    st.error("Clé API manquante. Veuillez configurer les secrets Streamlit.")
                else:
                    st.session_state.messages.append({"role": "user", "content": prompt})
                    with st.chat_message("user"):
                        st.markdown(prompt)
                        
                    contexte = df_anomalies.head(20).to_string() if not df_anomalies.empty else "Aucune anomalie trouvée."
                    
                    with st.chat_message("assistant"):
                        with st.spinner("L'agent réfléchit..."):
                            try:
                                client = Groq(api_key=api_key)
                                chat_completion = client.chat.completions.create(
                                    messages=[
                                        {"role": "system", "content": f"Tu es un contrôleur de gestion. Voici les anomalies trouvées :\n{contexte}\nRéponds aux questions de manière professionnelle et concise."},
                                        {"role": "user", "content": prompt}
                                    ],
                                    model="openai/gpt-oss-20b",
                                )
                                reponse = chat_completion.choices[0].message.content
                                st.markdown(reponse)
                                st.session_state.messages.append({"role": "assistant", "content": reponse})
                            except Exception as e:
                                st.error(f"Erreur : {e}")
                                
    except Exception as e:
        st.error(f"Erreur lors de la lecture du fichier : {e}")
else:
    st.info("👆 En attente du fichier Excel pour démarrer l'analyse.")
