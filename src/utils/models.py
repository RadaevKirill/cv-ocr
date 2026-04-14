from dataclasses import dataclass
from typing import List, Tuple





@dataclass
class SvtAnnotation:
    path: str
    bboxes: List[Tuple[int, int, int, int, ]]
    labels: List[str]

    @property
    def num_boxes(self):
        return len(self.bboxes)
    

SvtAnnotations = List[SvtAnnotation]