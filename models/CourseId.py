import re
from typing import Tuple


class CourseId:
    """Holds the structured information in a course id string"""

    def __init__(self, course_id: str):
        self.course_id = course_id
        self.version, rest = course_id.split(":")

        self.org, name_segment, term_segment = rest.split("+")

        self.course_name, self.course_part, self.is_online = self._parse_name_segment(
            name_segment
        )

        # set the year and semester
        self.year, self.term = self._parse_term_segment(term_segment)

    def _parse_name_segment(self, name_segment) -> Tuple[str, int, bool]:
        """parses name segments like `CS1301` or `CS1301XII`,
        to check if course is online and if so, which part"""
        # default values
        course_name = name_segment
        course_part = -1  # -1 means has no parts
        is_online = False

        online_parts = ["XI", "XII", "XIII", "XIV", "XV", "XVI"]
        for i, part in enumerate(online_parts):
            if name_segment.endswith(part):
                course_name = name_segment.upper().split("X")[0]
                course_part = i + 1
                is_online = True
                break

        return course_name, course_part, is_online

    def _parse_term_segment(self, term_segment) -> Tuple[int, str]:
        """parses term segment (ex: 1T2021a) into year and semester"""
        matches = re.match(r"([1|2]T)(\d{,4})(.*)", term_segment)
        term_code = matches.group(1)
        year = int(matches.group(2))
        last = matches.group(3)

        term = ""
        if term_code == "1T":
            term = "spring"
        elif term_code == "2T" and last == "a":
            term = "fall"
        else:
            term = "summer"

        return year, term

    def __str__(self):
        return self.course_id
