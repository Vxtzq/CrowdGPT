"""Exceptions shared by the networking, training and UI layers."""


class AuthRejected(Exception):
    pass


class CohortAbort(Exception):
    pass


class CohortMemoryAbort(CohortAbort):
    """A cohort round ran out of accelerator memory (the round cannot fall back to CPU)."""


class CohortKernelAbort(CohortAbort):
    """A cohort round cannot honor its required kernel and must rejoin as another kernel."""


class ArchIncompatible(Exception):
    pass


class CoordinatorRejected(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status  # HTTP 403 or 426


class UploadUnconfirmed(Exception):
    pass  # the delta may have landed, but the coordinator never said so
