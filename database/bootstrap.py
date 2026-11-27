"""Prepare the demo database for the Streamlit dashboard."""

import streamlit as st

from database.import_predictions import import_predictions
from alerts.generate_alerts import generate_alerts


@st.cache_resource(show_spinner="Preparing weather database...")
def ensure_demo_database():
    """Create tables and import demo predictions/alerts once per app process."""
    import_predictions()
    generate_alerts()
    return True
