"""Write the API's OpenAPI (Swagger) specification to openapi.json.

Run from the project folder after changing the API:
  python export_openapi.py
"""
import json
import os

import api

SPEC_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "openapi.json")


def main():
    with open(SPEC_FILE, "w", encoding="utf-8") as f:
        json.dump(api.app.openapi(), f, indent=2)
        f.write("\n")
    print(f"Wrote {SPEC_FILE}")


if __name__ == "__main__":
    main()
