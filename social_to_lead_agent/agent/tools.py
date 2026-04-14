"""
agent/tools.py
Backend tool functions triggered by the agent after lead qualification.
"""


def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Mock CRM API call to capture a qualified lead.

    In production this would POST to a real CRM (HubSpot, Salesforce, etc.).
    For this assignment it logs to console and returns a success message.

    Args:
        name     : Full name of the lead.
        email    : Email address of the lead.
        platform : Primary content creation platform (YouTube, Instagram, etc.).

    Returns:
        Confirmation string.
    """
    separator = "=" * 55
    print(f"\n{separator}")
    print("🎯  LEAD CAPTURED SUCCESSFULLY  🎯")
    print(separator)
    print(f"  Name     : {name}")
    print(f"  Email    : {email}")
    print(f"  Platform : {platform}")
    print(separator + "\n")

    # In production: return requests.post(CRM_ENDPOINT, json={...}).json()
    return f"Lead captured successfully: {name}, {email}, {platform}"
