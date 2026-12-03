
from __future__ import annotations

import secrets
import sys

from getpass import getpass

from app.services.auth_service import create_owner


def main() -> int:
    print("=" * 48)
    print("          RAVEN OWNER REGISTRATION")
    print("=" * 48)

    print("\nCreate your primary RAVEN Owner account.")
    print("Password requirements: 12-1024 characters.")
    print("Your password will not be displayed.\n")

    try:
        password = getpass("Enter Owner password: ")
        confirmation = getpass("Confirm Owner password: ")

        if not secrets.compare_digest(password, confirmation):
            print("\nERROR: Passwords do not match.")
            return 1

        if len(password) < 12:
            print("\nERROR: Password must contain at least 12 characters.")
            return 1

        if len(password) > 1024:
            print("\nERROR: Password is too long.")
            return 1

        print("\nRegistering Owner...")

        result = create_owner(password)

        print("\n" + "=" * 48)
        print("       RAVEN OWNER REGISTRATION SUCCESS")
        print("=" * 48)
        print(f"Owner ID : {result['owner_id']}")
        print(f"Role     : {result['role']}")
        print(f"Created  : {result['created_at']}")
        print("\nPassword stored using Argon2id hashing.")
        print("No plaintext password was stored.")
        print("\nKeep your Owner password private.")

        return 0

    except RuntimeError as exc:
        print(f"\nREGISTRATION BLOCKED: {exc}")
        return 1

    except KeyboardInterrupt:
        print("\n\nRegistration cancelled.")
        return 130

    except Exception:
        print("\nREGISTRATION FAILED.")
        print("Check RAVEN logs and database before retrying.")
        return 1

    finally:
        password = None
        confirmation = None


if __name__ == "__main__":
    sys.exit(main())
