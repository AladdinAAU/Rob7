"""Real encrypted loopback transport with temporary trust, no system CA changes."""
import shutil
import socket
import subprocess
import threading
import time
import pytest
from conftest import observation
from x30_object_memory.service import make_http_server
from x30_object_memory.upload import Uploader


def test_tls_upload_validates_certificate_and_tolerates_one_stalled_handshake(factory,tmp_path,monkeypatch):
    openssl=shutil.which('openssl')
    if not openssl:pytest.skip('OpenSSL CLI is needed to generate a temporary certificate')
    cert,key=tmp_path/'cert.pem',tmp_path/'key.pem'
    subprocess.run([openssl,'req','-x509','-newkey','rsa:2048','-nodes','-keyout',str(key),
                    '-out',str(cert),'-days','1','-subj','/CN=127.0.0.1',
                    '-addext','subjectAltName=IP:127.0.0.1'],check=True,capture_output=True)
    memory=factory();token='temporary-tls-test-token'
    server=make_http_server(memory,token,tls_cert=str(cert),tls_key=str(key))
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    stalled=None
    try:
        url=f'https://127.0.0.1:{server.server_port}'
        with pytest.raises(OSError):
            Uploader(url,token)(observation())  # Self-signed CA has not been trusted.
        monkeypatch.setenv('SSL_CERT_FILE',str(cert))
        stalled=socket.create_connection(('127.0.0.1',server.server_port),timeout=2)
        start=time.monotonic()
        receipt=Uploader(url,token)(observation())
        assert receipt['processing_status']=='applied' and time.monotonic()-start<4.
        assert memory.objects()['revision']==1
    finally:
        if stalled:stalled.close()
        server.shutdown();server.server_close();worker.join(3)
