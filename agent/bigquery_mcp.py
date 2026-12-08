import os
import google.auth
import google.auth.transport.requests
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset

_creds = None

def _auth_headers(_ctx=None):
    global _creds
    if _creds is None:
        _creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    if not _creds.valid:
        _creds.refresh(google.auth.transport.requests.Request())
    return {
        "Authorization": f"Bearer {_creds.token}",
        "x-goog-user-project": os.environ["GOOGLE_CLOUD_PROJECT"],
    }

def bigquery_mcp_toolset():
    return McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="https://bigquery.googleapis.com/mcp", timeout=30.0
        ),
        header_provider=_auth_headers,
    )