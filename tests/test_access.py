"""Access-control tests. The database is disconnected BEFORE import and the destructive function is mocked: nothing real can be touched."""
import os, sys, unittest
from unittest import mock
os.environ.update(DATABASE_URL="", NVIDIA_API_KEY="", API_KEY="", VITAL_POC="0")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); os.chdir(os.path.join(os.path.dirname(__file__), ".."))
import web, web.routes as routes
LAN = {"REMOTE_ADDR": "192.168.0.50"}; LOCAL = {"REMOTE_ADDR": "127.0.0.1"}
class Access(unittest.TestCase):
    def setUp(self):
        self.c = web.app.test_client(); self.wipe = mock.patch.object(routes, "clear_all_patients").start()
        mock.patch.object(routes, "get_all_patients", return_value=[{"id": "x", "name": "Secret Patient"}]).start()
        mock.patch.object(routes, "get_waiting_patients", return_value=[]).start(); self.addCleanup(mock.patch.stopall)
    def test_lan_cannot_wipe_queue(self):
        r = self.c.delete("/api/triage_queue", environ_base=LAN); self.assertFalse(self.wipe.called); self.assertIn(r.status_code, (401, 403))
    def test_lan_cannot_read_patients_or_camera(self):
        for u in ("/api/triage_queue", "/status", "/session_summary", "/poc/index.html", "/api/uploaded_videos"):
            self.assertEqual(self.c.get(u, environ_base=LAN).status_code, 403, u)
    def test_lan_can_read_public_board(self): self.assertEqual(self.c.get("/api/waiting_room", environ_base=LAN).status_code, 200)
    def test_dashboard_still_works(self):
        h = {"Origin": "http://localhost:3000"}; self.assertEqual(self.c.get("/api/triage_queue", headers=h, environ_base=LOCAL).status_code, 200)
        self.assertEqual(self.c.delete("/api/triage_queue", headers=h, environ_base=LOCAL).status_code, 200); self.assertTrue(self.wipe.called)
    def test_hostile_website_cannot_drive_local_app(self):
        with mock.patch.object(routes, "set_patient_status") as s, mock.patch.object(routes, "_waiting_list", return_value=[dict(status="waiting", id="1", token="A", esi_level=1)]):
            r = self.c.post("/api/queue/call_next", headers={"Origin": "https://evil.example"}, environ_base=LOCAL); self.assertEqual(r.status_code, 403); self.assertFalse(s.called)
    def test_dns_rebinding(self): self.assertEqual(self.c.get("/api/triage_queue", headers={"Host": "evil.example:5002"}, environ_base=LOCAL).status_code, 403)
    def test_lan_with_key(self):
        with mock.patch.object(web, "API_KEY", "k"): self.assertEqual(self.c.get("/api/triage_queue", headers={"X-API-Key": "k", "Host": "192.168.0.2:5002"}, environ_base=LAN).status_code, 200)
    def test_db_errors_do_not_leak(self):
        with mock.patch.object(routes, "get_all_patients", side_effect=Exception('connection to "ep-secret.neon.tech" user "owner" failed')):
            r = self.c.get("/api/triage_queue", environ_base=LOCAL); self.assertEqual(r.status_code, 503); self.assertNotIn(b"neon.tech", r.data)
    def test_traversal(self):
        for u in ("/poc/../../.env", "/poc/..%2f..%2f.env", "/poc/%2e%2e/%2e%2e/.env"): self.assertEqual(self.c.get(u, environ_base=LOCAL).status_code, 404, u)
    def test_binds_loopback_by_default(self): self.assertNotIn("host='0.0.0.0'", open("app.py").read())
if __name__ == "__main__": unittest.main()
