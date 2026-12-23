"""Who may talk to the API. Default = this computer only.

* Another machine on the network gets only the public waiting-room endpoints, unless it sends the right X-API-Key
  (API_KEY in .env) or VITAL_ALLOW_LAN=1 is set (container / trusted network).
* A web page from another site cannot drive the local app: state-changing requests with a foreign Origin are refused, and so
  are requests whose Host is not a local name (DNS rebinding).
"""
import hmac
import ipaddress
import os

from flask import jsonify, request

PUBLIC = ("/api/waiting_room", "/api/token/")
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _loopback(addr) -> bool:
    try:
        ip = ipaddress.ip_address(addr or "")
        return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback
    except ValueError:
        return False


def install(app, get_key, origins):
    @app.before_request
    def _guard():
        origin = request.headers.get("Origin")
        if request.method not in ("GET", "HEAD", "OPTIONS") and origin and origin not in origins:
            return jsonify({"success": False, "error": "Request from another website refused."}), 403
        key = get_key()
        if key and hmac.compare_digest(request.headers.get("X-API-Key", "").encode(), key.encode()):
            return None
        if os.getenv("VITAL_ALLOW_LAN", "0") == "1" or request.path.startswith(PUBLIC):
            return None
        if not _loopback(request.remote_addr):
            return jsonify({"success": False, "error": "This computer only. Set API_KEY or VITAL_ALLOW_LAN=1 to allow the network."}), 403
        host = request.host.rsplit(":", 1)[0].strip("[]").lower()
        if host not in LOCAL_HOSTS:
            return jsonify({"success": False, "error": "Unknown host name."}), 403
        return None
