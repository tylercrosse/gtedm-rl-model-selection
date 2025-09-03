from pathlib import Path
import sys


# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from typing import List, Optional
from psycopg2.extras import RealDictRow
from collections import deque
import jsonpickle
from models.CourseId import CourseId
from models.ContentNodeDirectory import ContentNodeDirectory
from models.ContentNode import ContentNode

from db.queries.psql.course_data_queries import get_all_course_structure


class Course:
    """
    Represents an EdX course.
    """

    def __init__(self, id):
        self.id = id
        self._course_id = CourseId(id)
        self.root: ContentNode = None
        self.directory: ContentNodeDirectory = ContentNodeDirectory()

        # fetch data and assemble directory and tree
        self._initialize()

        # course properties
        self.version = self._course_id.version
        self.org = self._course_id.org
        self.course_name = self._course_id.course_name
        self.course_part = self._course_id.course_part
        self.is_online = self._course_id.is_online
        self.year = self._course_id.year
        self.term = self._course_id.term

    def _initialize(self) -> None:
        """Called by __init__ to load course data.
        Fetches all of the content nodes from the database in one query
        (rather than fanning out into 1000s of queries) then populates
        the directory and sets the root node
        """
        rows = get_all_course_structure(self.id)

        self._build_directory_set_root(rows)
        self._build_content_tree()

    def _build_directory_set_root(self, rows: List[RealDictRow]) -> None:
        for row in rows:
            node = ContentNode(**row)

            self.directory.add_node(node)

            if node.category == "course":
                self.root = node

    def _build_content_tree(self, verbose=False) -> None:
        """Constructs a traversible tree of the content"""
        queue = deque([self.root])

        while queue:
            node = queue.popleft()
            if verbose:
                print(f"current node category={node.category}, id={node.usage_id}")

            for child_id in node.child_ids:
                # find the child node
                child = self.find_by_usage_id(child_id)
                # set child's parent to the current node
                child.parent = node
                # add child to current node's list of children
                node.children.append(child)
                # enqueue the child
                queue.append(child)

    def find_by_usage_id(self, usage_id: str) -> Optional[ContentNode]:
        return self.directory.find_by_usage_id(usage_id)

    def find_by_block_id(self, block_id: str) -> Optional[ContentNode]:
        return self.directory.find_by_block_id(block_id)

    def to_json(self) -> str:
        return jsonpickle.encode(self, unpicklable=False)

    def print_preorder(self) -> None:
        self._print_preorder(self.root)

    def _print_preorder(self, root: ContentNode, depth: int = 0) -> None:
        """
        Print the course content in preorder (parents, then children)
        """
        if root:
            name = root.metadata.get("display_name", "*No display name*")
        indent = "\t" * depth
        print(f"{indent}{root.category} {name} {root.usage_id}")

        for child in root.children:
            self._print_preorder(child, depth + 1)
