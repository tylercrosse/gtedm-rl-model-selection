from typing import Optional
import jsonpickle
from models.ContentNode import ContentNode


class ContentNodeDirectory:
    """
    Holds mappings of usage_id to ContentNode and block_id to ContentNode
    for a single course.

    This can be used to find a node in a course's content tree
    without having to first traverse the tree
    """

    def __init__(self, **kwargs):
        self.course_id = kwargs.get("course_id")
        self.usage_id_to_node = {}
        self.block_id_to_node = {}

    def add_node(self, node: ContentNode) -> None:
        self.usage_id_to_node[node.usage_id] = node
        self.block_id_to_node[node.block_id] = node

    def find_by_usage_id(self, usage_id: str) -> Optional[ContentNode]:
        if usage_id in self.usage_id_to_node:
            return self.usage_id_to_node[usage_id]
        else:
            return None

    def find_by_block_id(self, block_id: str) -> Optional[ContentNode]:
        if block_id in self.block_id_to_node:
            return self.block_id_to_node[block_id]
        else:
            return None

    def to_json(self):
        return jsonpickle.encode(self, unpicklable=False)
