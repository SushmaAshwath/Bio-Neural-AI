import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import random

st.set_page_config(page_title="Bio-Inspired Neuro-AI", layout="wide")

# 1. Load the Artificial Neural Network Encoder
@st.cache_resource
def load_nn_brain():
    # This acts like a biological neural pathway, converting text into neural signals (vectors)
    return SentenceTransformer("all-MiniLM-L6-v2")

ai_neural_pathway = load_nn_brain()

# 2. Initialize the Local Vector Database (Long-Term Synaptic Memory)
@st.cache_resource
def init_synaptic_db():
    client = chromadb.PersistentClient(path="./synaptic_memory")
    return client.get_or_create_collection(name="neuro_knowledge")

synaptic_db = init_synaptic_db()

# 3. Core Pre-existing Dataset (The AI's "Innate Instinct" Knowledge)
INNATE_KNOWLEDGE = {
    "bio_1": "Biological neurons transmit signals via electrical impulses across gaps called synapses.",
    "bio_2": "Artificial Neural Networks mimic this by passing numerical values through weighted connections.",
    "bio_3": "Synaptic Plasticity means biological brains change and learn by altering connection strengths over time."
}

# Seed the database with innate knowledge if it's completely empty
if synaptic_db.count() == 0:
    for doc_id, text in INNATE_KNOWLEDGE.items():
        embedding = ai_neural_pathway.encode(text).tolist()
        synaptic_db.add(ids=[doc_id], embeddings=[embedding], documents=[text])

# --- UI DISPLAY ---
st.title("🧠 Biological vs. Artificial Neural Learning System")
st.write("This interactive prototype maps human biological memory concepts directly to an Artificial Neural Network.")

# Concept explanation block
st.info("""
🔬 **How the AI learns like a Brain:**
* **Biological Brain:** Receives sensory input ➔ Neurons fire ➔ Synapses adjust connection strength (Learning) ➔ Knowledge is stored.
* **This AI System:** Receives text input ➔ Neural Network encodes text into mathematical coordinates (Embeddings) ➔ ChromaDB permanently locks it in (Synaptic Memory).
""")

col1, col2 = st.columns([1, 1])

# LEFT SIDE: The Learning/Input Mechanism (Synaptic Input)
with col1:
    st.subheader("📥 Stimulate Neural Pathways (Provide Input)")
    user_input = st.text_area("Enter a fact, concept, or piece of data for the AI to learn:", 
                              placeholder="Example: Human brains contain roughly 86 billion biological neurons.")
    
    if st.button("🔥 Fire Neurons / Commit to Long-Term Memory"):
        if user_input.strip():
            # Create a unique synaptic node ID
            node_id = f"synapse_node_{synaptic_db.count() + 1}"
            
            # The artificial neural network processes the sentence structure
            neural_embedding = ai_neural_pathway.encode(user_input).tolist()
            
            # Save permanently to our vector database (simulating synaptic structural growth)
            synaptic_db.add(ids=[node_id], embeddings=[neural_embedding], documents=[user_input])
            
            st.success(f"⚡ Neurons Fired! Input encoded into a {len(neural_embedding)}-dimensional vector. Stored in Synaptic Node: {node_id}")
            
            # Display simulated neural activity metrics
            st.metric(label="Simulated Synaptic Connection Weight Increase", value=f"+{random.uniform(0.1, 0.9):.4f} Hz")
        else:
            st.warning("Please input data to stimulate the neural pathways.")

    st.markdown("---")
    st.subheader("🔍 Map of Current Synaptic Network (Database View)")
    if st.button("Scan All Active Memories"):
        memories = synaptic_db.get()
        if memories['documents']:
            for idx, doc in enumerate(memories['documents']):
                st.code(f"📍 Node [{memories['ids'][idx]}] ➔ Memory: {doc}")
        else:
            st.write("Synaptic network database is completely empty.")

# RIGHT SIDE: The Recall Mechanism (Interactive Chat)
with col2:
    st.subheader("💬 Query the Neural Network (Recall & Chat)")
    query = st.text_input("Ask the chatbot a question to trigger recall:", placeholder="How do artificial networks mimic biological ones?")
    
    if query:
        # Convert user's question into matching neural vector signals
        query_vector = ai_neural_pathway.encode(query).tolist()
        
        # Query the database dataset to pull out contextually relevant data
        results = synaptic_db.query(query_embeddings=[query_vector], n_results=2)
        
        st.markdown("### 🤖 Chatbot Cognitive Response:")
        if results['documents'] and len(results['documents'][0]) > 0:
            st.write("The AI network matched your query's electrical signals to these saved memories:")
            for matched_memory in results['documents'][0]:
                st.success(f"💡 *\"{matched_memory}\"*")
        else:
            st.error("🤖 No strong synaptic connections matched that query. Try training the network on the left first!")