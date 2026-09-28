"""Streamlit UI for the Secure Video Share System: Encrypt, Decrypt and Tests tabs.

All logic lives in importable modules; this file only handles the UI.
"""

import streamlit as st

st.set_page_config(page_title="Secure Video Share", layout="centered")
st.title("Secure Video Share")

encrypt_tab, decrypt_tab, tests_tab = st.tabs(["Encrypt", "Decrypt", "Tests"])

with encrypt_tab:
    st.info("Not implemented yet (build step 5).")

with decrypt_tab:
    st.info("Not implemented yet (build step 5).")

with tests_tab:
    st.info("Not implemented yet (build step 6).")
