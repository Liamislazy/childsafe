"""Terms of use: served at /terms, linked from the page, and asked before the camera starts."""
from fastapi.testclient import TestClient

from childsafe.web.app import create_app
from test_web_runtime import runtime


def test_terms_page_is_served_and_the_camera_waits_for_consent():
    demo = runtime('empty')
    try:
        client = TestClient(create_app(demo))
        terms = client.get('/terms')
        index = client.get('/').text
    finally:
        demo.close()
    assert terms.status_code == 200
    text = terms.text
    for phrase in ('không thay thế', 'không ghi video', 'không gửi hình ảnh', 'không nhận dạng danh tính',
                   'AGPL-3.0', 'ChildSUn', 'Rút lại đồng ý'):
        assert phrase in text, phrase
    version = text.split('id="termsVersion">')[1].split('<')[0]
    assert f"TERMS_VERSION = '{version}'" in index         # page and terms ask for the same version
    assert 'href="/terms"' in index and 'id="termsDialog"' in index
    assert "if (!termsAccepted()) { pendingFile = file; askTerms(); return; }" in index   # camera and video file


def test_android_app_asks_for_the_same_terms_version():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    html = (root / 'src/childsafe/web/static/terms.html').read_text(encoding='utf-8')
    kotlin = (root / 'android/app/src/main/kotlin/vn/childsafe/app/Terms.kt').read_text(encoding='utf-8')
    version = html.split('id="termsVersion">')[1].split('<')[0]
    assert f'const val VERSION = "{version}"' in kotlin
