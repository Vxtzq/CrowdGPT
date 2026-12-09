"""Exceptions shared by the networking, training and UI layers."""


class AuthRejected(Exception): pass
class CohortAbort(Exception): pass
class ArchIncompatible(Exception): pass
class CoordinatorRejected(Exception):
    def __init__(self, message, status=None): super().__init__(message); self.status = status   # HTTP 403 or 426
