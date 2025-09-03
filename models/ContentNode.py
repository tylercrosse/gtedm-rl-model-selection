import jsonpickle

class ContentNode:
    """
    Represents a node in the content tree of a course.
    In EdX terminology a node is also known as an "XBlock."
    The leaf node types represent actual course content items,
    while nodes higher in the tree are content containers
    equivalent to sections, chapters, units, etc.

    Properties:

    - `usage_id`: the identifier of the XBlock,
    taking the format {block-version}:{course_id}+type@{block_type}@{type}@{block_id}
    - `block_id`: a guid string at the end of the usage_id. Note that for the root
    node, the block_id is `course`.
    - `course_id`: the id of the course the content node belongs to
    - `parent`: the parent's node (None for the root node)
    - `children`: list of child nodes (can be empty)
    - `parent_id`: the parent node's `usage_id`
    - `child_ids`: list of the childrens' `usage_id`s
    - `category`: `course`, `chapter`, `sequential`, `vertical`,
    or a content item type (`html`, `lti_consumer`, `poll`, `problem`, `video`)
    - `metadata`: a dictionary of additional key-values which vary from item to item
    """

    def __init__(self, **kwargs):
        self.usage_id = kwargs.get("id", None)
        self.block_id = kwargs.get("id").split("@")[-1]
        self.course_id = kwargs.get("course_id", None)
        self.parent_id = kwargs.get("parent")
        self.child_ids = kwargs.get("children")
        self.parent = None
        self.children = []
        self.category = kwargs.get("category", None)
        self.metadata = kwargs.get("metadata", {})
        self.display_name = (
            None
            if "display_name" not in self.metadata
            else self.metadata["display_name"]
        )

    def to_json(self):
        return jsonpickle.encode(self, unpicklable=False)
