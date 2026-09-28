"""The single error type for every decryption or extraction failure."""

GENERIC_MESSAGE = "Wrong password or corrupted data."


class DecryptionError(Exception):
    """Raised for any failure to recover a hidden message.

    The message is always the same generic text, whatever step failed, so
    callers and users cannot tell a wrong password from damaged data.
    """

    def __init__(self) -> None:
        super().__init__(GENERIC_MESSAGE)
