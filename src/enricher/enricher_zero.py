#!/usr/bin/env python3

from .enricher_base import EnricherBase


class EnricherZero(EnricherBase):

    def __init__(self, config: str) -> None:
        super().__init__(config=config)


    def enrich(self) -> None:
        self.data_hot_aug = self.data_hot[self.base_schema]
        self.data_test_aug = self.data_test[self.base_schema]



