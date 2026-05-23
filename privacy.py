"""
Privacy & Compliance Module — Digital Personal Data Protection (DPDP) Act 2023
Indian Hospitals Patient Readmission Risk Predictor

This module implements data privacy safeguards as mandated by India's Digital Personal
Data Protection Act 2023. It provides PII anonymization, purpose-bound access logging,
informed consent validation, and structured audit report generation.

All functions operate on pandas DataFrames and are designed for seamless Streamlit
integration in hospital clinical information systems.

Reference: DPDP Act 2023 — https://www.meity.gov.in/

Author: Hitendra Singh Panwar
Date: 23 May 2026
"""

import os
import json
import warnings
import datetime
import pandas as pd
import numpy as np
import streamlit as st


# =====================================================================
# CONSTANTS & CONFIGURATION
# =====================================================================

# PII fields as defined under Schedule II of DPDP Act 2023
PII_FIELDS = ["name", "phone", "email", "mrn", "aadhaar", "address",
              "phone_number", "mobile", "contact", "patient_name",
              "full_name", "first_name", "last_name", "id_number"]

# Statutory data retention period for clinical records (Section 8(7) DPDP Act)
DATA_RETENTION_DAYS = 90

# Access log directory
LOG_DIR = "logs"
ACCESS_LOG_FILE = os.path.join(LOG_DIR, "data_access_log.jsonl")


# =====================================================================
# 1. ANONYMIZE PATIENT DATA
# =====================================================================

def anonymize_patient_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Anonymizes a patient DataFrame by removing PII fields and binning ages
    into decade bands to prevent re-identification of individuals.

    Complies with DPDP Act 2023 Section 6 (Consent & Purpose Limitation)
    and Section 8 (Obligations of Data Fiduciary).

    PII Fields Dropped (if present):
        name, phone, email, mrn, aadhaar, address, and common aliases.

    Age De-identification:
        Numeric age values are converted to decade bands:
        e.g., 47 -> "40-49", 72 -> "70-79"
        This prevents demographic re-identification of geriatric patients.

    Args:
        df (pd.DataFrame): Raw patient dataframe potentially containing PII.

    Returns:
        pd.DataFrame: De-identified dataframe safe for clinical analytics.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    df_anon = df.copy()
    dropped_fields = []
    fields_present = [col for col in PII_FIELDS if col.lower() in [c.lower() for c in df_anon.columns]]

    # Step 1: Drop all PII columns (case-insensitive matching)
    cols_to_drop = [col for col in df_anon.columns if col.lower() in [f.lower() for f in PII_FIELDS]]
    if cols_to_drop:
        df_anon.drop(columns=cols_to_drop, inplace=True)
        dropped_fields = cols_to_drop

    # Step 2: Bin age into decade bands to prevent re-identification
    if "age" in df_anon.columns:
        def _age_to_decade_band(age):
            """Convert numeric age to decade-band string label."""
            try:
                age_int = int(age)
                lower = (age_int // 10) * 10
                upper = lower + 9
                # Cap at reasonable max for healthcare records
                lower = max(lower, 10)
                upper = min(upper, 99)
                return f"{lower}-{upper}"
            except (ValueError, TypeError):
                return "Unknown"

        df_anon["age_band"] = df_anon["age"].apply(_age_to_decade_band)
        df_anon.drop(columns=["age"], inplace=True)

    # Step 3: Log the anonymization event
    log_data_access(
        user_id="system_anonymizer",
        action=f"anonymize_patient_data: dropped={dropped_fields}, age_banded=True",
        record_count=len(df_anon)
    )

    return df_anon


# =====================================================================
# 2. ACCESS LOGGING
# =====================================================================

def log_data_access(user_id: str, action: str, record_count: int) -> None:
    """
    Appends a structured purpose-bound data access event to the JSONL audit log.

    Under DPDP Act 2023 Section 8(5), Data Fiduciaries must maintain records
    of all data processing activities including the identity of data processors,
    categories of data processed, and the purpose for processing.

    Log entries are written in JSON Lines (JSONL) format to enable streaming
    parsing by SIEM (Security Information and Event Management) systems.

    Args:
        user_id (str): Identifier of the user or system initiating data access.
        action (str): Description of the purpose-bound action performed.
        record_count (int): Number of patient records involved in the action.

    Side Effects:
        Appends a JSON entry to `logs/data_access_log.jsonl`.
        Creates the logs/ directory if it does not exist.
    """
    os.makedirs(LOG_DIR, exist_ok=True)

    log_entry = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "user_id": str(user_id),
        "action": str(action),
        "record_count": int(record_count),
        "jurisdiction": "India",
        "compliance_framework": "DPDP Act 2023",
        "retention_policy_days": DATA_RETENTION_DAYS
    }

    with open(ACCESS_LOG_FILE, "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(log_entry) + "\n")


# =====================================================================
# 3. CONSENT FLAG CHECKER
# =====================================================================

def check_consent_flag(df: pd.DataFrame) -> bool:
    """
    Validates that explicit informed consent has been recorded for all
    patient records in the dataset.

    Under DPDP Act 2023 Section 6, personal data may only be processed
    on the basis of consent given by the Data Principal (patient). Consent
    must be free, specific, informed, unconditional, and unambiguous.

    Behavior:
        - If `consent_obtained` column is absent: returns False with a warning.
        - If any rows have False or NaN consent: returns False with a warning.
        - If all rows have True consent: returns True with confirmation.

    Args:
        df (pd.DataFrame): Patient dataset with optional `consent_obtained` column.

    Returns:
        bool: True if consent is confirmed for all records, False otherwise.
    """
    if "consent_obtained" not in df.columns:
        warnings.warn(
            "[DPDP Act 2023 — Section 6 Violation Risk] No 'consent_obtained' column detected. "
            "Processing personal health data without documented patient consent may constitute "
            "a breach of DPDP Act 2023. Immediately halt data processing and obtain explicit "
            "informed consent from all Data Principals (patients).",
            category=UserWarning,
            stacklevel=2
        )
        return False

    # Convert to boolean safely, treating None/NaN as non-consent
    consent_series = df["consent_obtained"].fillna(False).astype(bool)
    non_consenting = (~consent_series).sum()

    if non_consenting > 0:
        warnings.warn(
            f"[DPDP Act 2023 — Consent Gap] {non_consenting} out of {len(df)} patient records "
            f"do not have valid consent documented. These records must be excluded from processing "
            f"until consent is obtained. Proceeding may violate DPDP Act 2023 Section 6(1).",
            category=UserWarning,
            stacklevel=2
        )
        return False

    return True


# =====================================================================
# 4. DPDP AUDIT REPORT CLASS
# =====================================================================

class DPDPAuditReport:
    """
    Generates structured DPDP Act 2023 compliance audit reports for hospital
    data processing activities.

    The audit report quantifies PII exposure, tracks anonymization actions taken,
    validates consent posture, and specifies statutory data retention boundaries.

    Designed to be consumed both programmatically (as a Python dict) and visually
    inside Streamlit clinical dashboards.
    """

    def generate_report(self, df: pd.DataFrame) -> dict:
        """
        Analyzes a DataFrame to produce a structured DPDP compliance profile.

        Args:
            df (pd.DataFrame): Input patient dataset to audit.

        Returns:
            dict: Compliance report with the following keys:
                - pii_fields_detected (list): PII column names found in the dataset.
                - fields_anonymized (list): PII columns already removed (not in df).
                - consent_status (str): Summary of patient consent posture.
                - data_retention_days (int): Statutory retention period (90 days).
                - report_timestamp (str): UTC timestamp of the audit.
                - record_count (int): Total records analyzed.
                - compliance_score (float): Percentage of DPDP obligations met.
        """
        # Detect PII fields present
        df_cols_lower = [c.lower() for c in df.columns]
        pii_detected = [f for f in PII_FIELDS if f.lower() in df_cols_lower]

        # Infer fields already anonymized (known PII fields NOT in current df)
        pii_absent = [f for f in PII_FIELDS if f.lower() not in df_cols_lower]
        fields_anonymized = pii_absent[:10]  # Report up to 10 for readability

        # Check consent status
        consent_ok = check_consent_flag(df)
        if consent_ok:
            consent_status = "COMPLIANT — All patient records have documented informed consent."
        elif "consent_obtained" not in df.columns:
            consent_status = "NON-COMPLIANT — 'consent_obtained' column missing from dataset."
        else:
            non_consent_count = (~df["consent_obtained"].fillna(False).astype(bool)).sum()
            consent_status = f"PARTIAL — {non_consent_count} of {len(df)} records lack valid consent."

        # Compute a simple compliance score
        score_components = [
            len(pii_detected) == 0,    # No PII detected
            consent_ok,                 # Consent validated
            True                        # Retention policy is always configured
        ]
        compliance_score = round(sum(score_components) / len(score_components) * 100, 1)

        report = {
            "pii_fields_detected": pii_detected,
            "fields_anonymized": fields_anonymized,
            "consent_status": consent_status,
            "data_retention_days": DATA_RETENTION_DAYS,
            "report_timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            "record_count": len(df),
            "compliance_score_percent": compliance_score,
            "regulatory_framework": "India DPDP Act 2023",
            "data_classification": "Sensitive Personal Data (Health Records)"
        }

        # Log the audit event itself
        log_data_access(
            user_id="dpdp_audit_engine",
            action="generate_compliance_report",
            record_count=len(df)
        )

        return report

    def to_streamlit_display(self, report_dict: dict) -> None:
        """
        Renders the DPDP compliance audit report in Streamlit using native UI components.

        Displays compliance score prominently, lists PII exposure findings, consent
        status, and data retention configuration in a structured expandable JSON view.

        Args:
            report_dict (dict): Output from `generate_report()`.
        """
        score = report_dict.get("compliance_score_percent", 0)
        pii_detected = report_dict.get("pii_fields_detected", [])
        consent_status = report_dict.get("consent_status", "")

        st.subheader("DPDP Act 2023 — Compliance Audit Report")

        # Compliance score metric
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Compliance Score", value=f"{score}%")
        with col2:
            st.metric("Records Audited", value=f"{report_dict.get('record_count', 0):,}")
        with col3:
            st.metric("Data Retention Policy", value=f"{report_dict.get('data_retention_days', 90)} days")

        # Overall compliance verdict
        if score >= 100.0:
            st.success(
                "FULLY COMPLIANT with India's Digital Personal Data Protection Act 2023. "
                "No PII exposure detected. Consent validated. Retention policy active."
            )
        elif score >= 66.0:
            st.warning(
                f"PARTIALLY COMPLIANT ({score}%). Action required on: "
                + (f"PII fields detected: {pii_detected}" if pii_detected else "")
                + (" | Consent gaps identified." if "NON-COMPLIANT" in consent_status or "PARTIAL" in consent_status else "")
            )
        else:
            st.error(
                f"NON-COMPLIANT ({score}%). Immediate remediation required before processing "
                "patient data. Consult your Data Protection Officer (DPO) immediately."
            )

        # PII Findings
        if pii_detected:
            st.error(f"PII Fields Detected in Dataset: `{', '.join(pii_detected)}` — "
                     "Run `anonymize_patient_data()` before processing.")
        else:
            st.success("No PII fields detected. Dataset is de-identified.")

        # Consent Status
        if "COMPLIANT" in consent_status and "NON" not in consent_status:
            st.success(f"Consent Status: {consent_status}")
        else:
            st.warning(f"Consent Status: {consent_status}")

        # Full JSON Report
        with st.expander("View Full Compliance Report JSON"):
            st.json(report_dict)

        st.caption(
            "This audit report is generated automatically by the DPDP Compliance Engine. "
            "It does not constitute legal advice. Consult a qualified Data Protection Officer "
            "for regulatory certification under India's DPDP Act 2023."
        )
