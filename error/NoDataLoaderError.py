# -*- coding: utf-8 -*-


class NoDataLoaderError(Exception):
    """
    No dataloader.
    """
    def __init__(self, value):
        self.value = value

    def __str__(self):
        return repr(self.value)
