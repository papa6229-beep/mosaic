"""인터넷 보안 인증서를 윈도우 방식(브라우저와 같은 방식)으로 확인하게 함 — 이 파일을 맨 먼저 import 하면 적용됨.
파이썬 기본 방식은 윈도우에 미리 저장된 인증서만 봐서, 인증서를 아직 안 받아 둔 PC나 회사 보안 프로그램이 끼어 있는 PC에서는
'CERTIFICATE_VERIFY_FAILED'로 막힘 (브라우저는 되는데 프로그램만 안 되는 경우). 실패해도 아무 일 없이 넘어감"""
import sys

OK = False
for _m in ("truststore", "pip._vendor.truststore"):
    try:
        __import__(_m)
        sys.modules[_m].inject_into_ssl()
        OK = True
        break
    except Exception:
        pass
