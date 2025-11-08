import requests, streamlit as st

st.set_page_config(page_title='AskBit.AI — Policy Copilot', layout='wide')
st.title('AskBit.AI — Internal Policy Copilot (MVP)')
api_url = st.text_input('API URL', value='http://localhost:8000')

st.subheader('Ingest Documents')
ing_dir = st.text_input('Input directory', value='./data')
idx_dir = st.text_input('Index directory', value='./indices')
if st.button('Run Ingestion'):
    try:
        r = requests.post(f"{api_url}/ingest", json={'input_dir': ing_dir, 'index_dir': idx_dir}, timeout=120)
        st.success(r.json())
    except Exception as e:
        st.error(str(e))

st.subheader('Ask a Question')
q = st.text_input('Your question', value='Can I expense a laptop?')
top_k = st.slider('Top-K', 1, 10, 5)
if st.button('Ask'):
    try:
        r = requests.post(f"{api_url}/ask", json={'question': q, 'top_k': top_k, 'temperature': 0.0}, timeout=60)
        data = r.json()
        st.write('**Answer:**', data.get('answer'))
        st.write('**Clarification needed:**', data.get('clarification_needed'))
        st.write('**Redaction applied:**', data.get('redaction_applied'))
        st.write('**Used fallback (no LLM):**', data.get('used_fallback'))
        st.write('**Citations:**')
        for c in data.get('citations', []):
            st.code(f"{c['doc_id']} — page {c['page']} — score {c['score']:.3f}\n{c['snippet']}")
    except Exception as e:
        st.error(str(e))
