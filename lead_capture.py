"""
tools/lead_capture.py
Mock lead capture tool for AutoStream agent.
"""

import json
import datetime
from typing import Optional


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """
    Mock API function to capture a qualified lead.

    Args:
        name: Full name of the lead
        email: Email address of the lead
        platform: Creator platform (YouTube, Instagram, TikTok, etc.)

    Returns:
        dict with status and lead details
    """
    # Basic validation
    if not name or not email or not platform:
        return {
            "status": "error",
            "message": "All fields (name, email, platform) are required."
        }

    if "@" not in email or "." not in email.split("@")[-1]:
        return {
            "status": "error",
            "message": f"Invalid email format: {email}"
        }

    lead_id = f"LEAD-{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"

    print("\n" + "="*60)
    print("🎯 LEAD CAPTURED SUCCESSFULLY")
    print("="*60)
    print(f"Lead ID   : {lead_id}")
    print(f"Name      : {name}")
    print(f"Email     : {email}")
    print(f"Platform  : {platform}")
    print(f"Timestamp : {datetime.datetime.now().isoformat()}")
    print("="*60 + "\n")

    return {
        "status": "success",
        "lead_id": lead_id,
        "name": name,
        "email": email,
        "platform": platform,
        "timestamp": datetime.datetime.now().isoformat(),
        "message": f"Lead captured successfully: {name}, {email}, {platform}"
    }
