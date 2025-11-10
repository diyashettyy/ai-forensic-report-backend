import pandas as pd
import streamlit as st
import google.generativeai as genai # FIX: Import Google's library
import pdfplumber
from docx import Document
from sqlalchemy import create_engine

# --- Page Configuration ---
st.set_page_config(page_title="DocuBot", layout="wide")

st.title("📄 Document Summarization and Chatbot (Free Version)")
st.info(
    "This app uses Google's free Gemini API. Get your API key from Google AI Studio.")

# --- Session State Management ---
if "google_api_key" not in st.session_state:
    st.session_state.google_api_key = ""
if "messages" not in st.session_state:
    st.session_state.messages = []
if "gemini_model" not in st.session_state:
    st.session_state.gemini_model = None

# --- API Key Input and Client Initialization ---
if not st.session_state.google_api_key:
    # FIX: Ask for a Google API Key
    api_key = st.text_input("Enter your Google AI API Key to start:", type="password", key="api_key_input")
    if st.button("Set API Key and Start"):
        if api_key:
            st.session_state.google_api_key = api_key
            st.success("Google AI API Key set successfully!")
            st.rerun()
        else:
            st.error("Please enter a valid Google AI API Key.")
    st.stop()
else:
    # Initialize the client if it's not already set
    if not st.session_state.gemini_model:
        try:
            genai.configure(api_key=st.session_state.google_api_key)
            # Use a fast and capable free model
            st.session_state.gemini_model = genai.GenerativeModel('gemini-1.5-flash-latest')
        except Exception as e:
            st.error(f"Error initializing Google Gemini: {e}")
            st.session_state.google_api_key = "" # Reset key if invalid
            st.rerun()


# --- Database Connection (Example) ---
DATABASE_URI = 'mysql+pymysql://username:password@localhost/employees'
try:
    engine = create_engine(DATABASE_URI)
except Exception:
    engine = None

def save_dataframe_to_database(dataframe, table_name):
    if engine is None:
        st.error("Database connection is not configured. Cannot save data.")
        return
    try:
        dataframe.to_sql(table_name, engine, if_exists='replace', index=False)
        st.success(f"Data successfully saved to table '{table_name}' in the database.")
    except Exception as e:
        st.error(f"Failed to save to database: {e}")


# --- Google Gemini Helper Functions ---
def get_summary(file_content):
    """Generates a summary using the Gemini API."""
    if not file_content.strip() or st.session_state.gemini_model is None:
        return "The document appears to be empty or the model is not initialized."
    try:
        # FIX: Call the Gemini API
        prompt = "You are an expert summarizer. Please summarize the following document in about 100 words:\n\n" + file_content
        response = st.session_state.gemini_model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        st.error(f"Could not generate summary: {e}")
        return None

# --- Main Application Layout (Sidebar and Main Content) ---
with st.sidebar:
    st.header("Upload & Summarize")
    uploaded_file = st.file_uploader(
        "Upload a file for a quick summary",
        type=['txt', 'csv', 'pdf', 'docx', 'xlsx'],
        help="Upload a text, PDF, Word, or Excel/CSV document"
    )

    if uploaded_file is not None:
        with st.spinner("Reading and summarizing file..."):
            file_content = ""
            try:
                if uploaded_file.type == "text/plain":
                    file_content = uploaded_file.read().decode("utf-8")
                elif uploaded_file.type == "application/pdf":
                    with pdfplumber.open(uploaded_file) as pdf:
                        file_content = ''.join(page.extract_text() or '' for page in pdf.pages)
                elif uploaded_file.name.endswith('.docx'):
                    doc = Document(uploaded_file)
                    file_content = '\n'.join([para.text for para in doc.paragraphs])
                elif uploaded_file.name.endswith(('.csv', '.xlsx')):
                    df = pd.read_excel(uploaded_file) if uploaded_file.name.endswith('.xlsx') else pd.read_csv(uploaded_file)
                    st.write("Uploaded Data Preview:")
                    st.dataframe(df.head())
                    table_name = st.text_input("Enter database table name (optional):")
                    if st.button("Save to Database"):
                        if table_name and engine:
                            save_dataframe_to_database(df, table_name)
                        elif not table_name:
                            st.warning("Please enter a table name.")
                    file_content = df.to_string()

                summary = get_summary(file_content)
                if summary:
                    st.subheader("📄 File Summary")
                    st.write(summary)
            except Exception as e:
                st.error(f"Error processing file: {e}")

# --- Chatbot Interface ---
st.header("🤖 Chatbot")

# Display existing messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Get user input
prompt = st.chat_input("Type your message here...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # Generate and display assistant's response
    with st.spinner("Thinking..."):
        try:
            # FIX: Use Gemini model for chat
            if st.session_state.gemini_model:
                # The Gemini API expects a list of content, not role-based messages like OpenAI
                # For a simple chat, just sending the new prompt is enough.
                # For full history, you would need to format st.session_state.messages
                response = st.session_state.gemini_model.generate_content(prompt)
                msg_content = response.text
                st.session_state.messages.append({"role": "assistant", "content": msg_content})
                with st.chat_message("assistant"):
                    st.write(msg_content)
            else:
                st.error("Model not initialized. Please check your API key.")
        except Exception as e:
            st.error(f"An error occurred: {e}")

# Add a button to clear conversation history
if st.button('Clear Conversation'):
    st.session_state.messages = []
    st.rerun()