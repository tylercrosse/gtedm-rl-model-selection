
"""
EDX Event Filters Module

This module contains predefined lists of event types used for filtering and analyzing
EDX learning platform data. These filters are used to categorize and extract specific
types of student interactions and behaviors from EDX event logs.

Author: EDX Research Team
Date: 2025
"""

# Complete list of all event types and user attributes tracked in EDX analysis
# This includes user identification, various interaction events, and derived metrics
eventTypeList = [
    "user_id",
    # Video interaction events
    "load_video", "pause_video", "play_video", "seek_video",
    "stop_video", "complete_video", "speed_change_video",
    "hide_transcript", "show_transcript",
    # Problem/assessment interaction events
    "problem_check", "problem_check_fail", "problem_graded",
    "problem_check_fail", "problem_save", "problem_show", "save_problem_fail",
    "save_problem_success", "showanswer", "completion", "show_answer",

    ###
    # The Below are example aggregate fields that can be generated from edx Data
    ###
    # Derived metrics and aggregated data
    "grade", "sessionCount", "interactionCount", "videos_watched", "totalWatchedMinutes",
    "avgWatchTime", "problems_done", "avgScoreR", "avgFirstScore", "avgFinalScore", "avgRetries",
    # Temporal information
    "firstAccessDate", "lastAccessDate",
    # Student Classification label
    "studentCategory"
]

# Video-related event types filter
# Used to extract and analyze student video viewing behaviors and patterns
videoEventTypeFilter = [
    "load_video",           # When a video is loaded/initialized
    "pause_video",          # When a video is paused by the user
    "complete_video",       # When a video is watched to completion
    "hide_transcript",      # When video transcript is hidden
    "show_transcript",      # When video transcript is shown
    "play_video",           # When a video starts playing
    "seek_video",           # When user seeks/scrubs through video timeline
    "stop_video",           # When a video is stopped
    "speed_change_video",   # When video playback speed is changed
]

# Problem set and assessment event types filter
# Used to extract and analyze student problem-solving behaviors and assessment interactions
problemSetEventTypeFilter = [
    "problem_check",        # When a student submits an answer for checking
    "problem_check_fail",   # When a submitted answer is incorrect
    "problem_graded",       # When a problem is graded
    "problem_save",         # When a student saves their work on a problem
    "problem_show",         # When a problem is displayed to the student
    "save_problem_fail",    # When saving a problem fails
    "save_problem_success", # When saving a problem succeeds
    "showanswer"           # When the answer to a problem is revealed
]
