"""Prints the API description, from which the frontend's types are generated."""

import json

from researchmate.api.app import create_app

if __name__ == "__main__":
    print(json.dumps(create_app().openapi(), indent=1))
