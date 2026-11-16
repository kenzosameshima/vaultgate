"""Formats of the identifiers that cross trust boundaries."""

import re

# Door terminals: letters, digits, '.', '_' or '-', starting with a letter or digit.
STATION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# Enrolled people: lowercase letters, digits, '.', '_' or '-'.
USER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
