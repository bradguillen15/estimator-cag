"""The nginx gateway accepts what the API accepts."""

import re
from pathlib import Path

from app.services.attachments import MAX_ATTACHMENT_BYTES, MAX_ATTACHMENTS

TEMPLATE = Path(__file__).parents[1] / "gateway" / "nginx.conf.template"


def test_body_limit_fits_every_allowed_attachment_plus_the_form() -> None:
    match = re.search(r"client_max_body_size (\d+)m;", TEMPLATE.read_text())
    assert match and int(match.group(1)) * 1024 * 1024 >= MAX_ATTACHMENTS * MAX_ATTACHMENT_BYTES + 1024 * 1024


def test_the_public_port_reaches_the_api_so_its_redirects_keep_it() -> None:
    assert "proxy_set_header Host $http_host;" in TEMPLATE.read_text()
