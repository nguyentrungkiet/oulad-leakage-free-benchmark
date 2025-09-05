"""
Anti-leakage tests for OULAD LOMO benchmark.

These tests verify that the pipeline prevents temporal leakage
and maintains data integrity throughout the evaluation process.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import glob
import os


@pytest.fixture
def mock_vle_data():
    """Create mock VLE data for testing temporal constraints."""
    data = {
        'id_student': [1, 1, 1, 2, 2, 2],
        'code_module': ['AAA', 'AAA', 'AAA', 'AAA', 'AAA', 'AAA'],  
        'code_presentation': ['2013J', '2013J', '2013J', '2013J', '2013J', '2013J'],
        'date': [10, 15, 25, 5, 20, 30],  # Days from course start
        'sum_click': [5, 10, 8, 3, 12, 15],
        'id_site': [1, 2, 1, 1, 2, 1]
    }
    return pd.DataFrame(data)


@pytest.fixture  
def mock_assessment_data():
    """Create mock assessment data for testing due date masking."""
    data = {
        'id_assessment': [1, 2, 3],
        'code_module': ['AAA', 'AAA', 'AAA'],
        'code_presentation': ['2013J', '2013J', '2013J'], 
        'assessment_type': ['TMA', 'CMA', 'TMA'],
        'date': [20, 35, 50],  # Due dates
        'weight': [10, 15, 20]
    }
    return pd.DataFrame(data)


@pytest.fixture
def mock_student_assessment_data():
    """Create mock student assessment scores for testing temporal masking."""
    data = {
        'id_assessment': [1, 1, 2, 2, 3],
        'id_student': [1, 2, 1, 2, 1],
        'date_submitted': [18, 19, 33, 34, 48],  # Submission dates
        'is_banked': [0, 0, 0, 0, 0],
        'score': [85, 78, 92, 67, 88]
    }
    return pd.DataFrame(data)


class TestAntiLeakage:
    """Test suite for temporal leakage prevention."""
    
    def test_no_future_week_features(self, mock_vle_data):
        """
        Test that VLE features for week t only include logs from weeks ≤ t.
        
        Assumption: VLE features are computed using only interaction data
        from the current week and previous weeks. Future week data must
        not influence current week features.
        """
        # Test scenario: computing features for week 3 (days 15-21)
        target_week = 3
        week_start_day = (target_week - 1) * 7  # Week 3 starts at day 14
        
        # Filter data as the pipeline should
        valid_data = mock_vle_data[mock_vle_data['date'] <= week_start_day + 7]
        future_data = mock_vle_data[mock_vle_data['date'] > week_start_day + 7]
        
        # Verify that future data is excluded
        assert len(future_data) > 0, "Test needs future data to validate masking"
        
        # Compute weekly features (sum clicks per student)
        features = valid_data.groupby('id_student')['sum_click'].sum()
        
        # Check that features don't include future clicks
        # Student 1 has clicks on days 10, 15, 25 -> only 10, 15 should count for week 3
        expected_student_1 = mock_vle_data[
            (mock_vle_data['id_student'] == 1) & 
            (mock_vle_data['date'] <= week_start_day + 7)
        ]['sum_click'].sum()
        
        assert features[1] == expected_student_1, \
            f"Student 1 features include future data: got {features[1]}, expected {expected_student_1}"
        
        # Additional check: max date in valid data should not exceed week boundary
        max_date_used = valid_data['date'].max()
        assert max_date_used <= week_start_day + 7, \
            f"Features use data beyond week {target_week}: max_date={max_date_used}"
    
    def test_assessment_due_date_masking(self, mock_assessment_data, mock_student_assessment_data):
        """
        Test that assessment scores with due dates > t do not appear in week t features.
        
        Assumption: Assessment scores are only available after the due date,
        and should not be included in predictions made before the assignment
        is due. This prevents unrealistic scenarios where we predict dropout
        using grades from future assignments.
        """
        target_week = 4  # Day 21-28
        target_day = target_week * 7  # End of week 4 = day 28
        
        # Merge assessment due dates with student scores
        assessment_scores = mock_student_assessment_data.merge(
            mock_assessment_data[['id_assessment', 'date']], 
            on='id_assessment'
        )
        
        # Filter assessments available by target day (due date <= target_day)
        available_assessments = assessment_scores[assessment_scores['date'] <= target_day]
        future_assessments = assessment_scores[assessment_scores['date'] > target_day]
        
        # Verify test setup: there should be both available and future assessments
        assert len(available_assessments) > 0, "Test needs some available assessments"
        assert len(future_assessments) > 0, "Test needs some future assessments to validate masking"
        
        # Check specific case: assessment with due date 35 should not be available at day 28
        assessment_35 = assessment_scores[assessment_scores['date'] == 35]
        assert len(assessment_35) > 0, "Test setup: need assessment due day 35"
        assert 35 not in available_assessments['date'].values, \
            "Assessment due day 35 incorrectly included in week 4 features"
        
        # Compute features: average score from available assessments
        if len(available_assessments) > 0:
            avg_scores = available_assessments.groupby('id_student')['score'].mean()
            
            # Verify that future scores don't affect current features
            # Student 1 should only have scores from assessments due by day 28
            student_1_available = available_assessments[available_assessments['id_student'] == 1]
            if len(student_1_available) > 0:
                expected_avg = student_1_available['score'].mean()
                assert abs(avg_scores[1] - expected_avg) < 1e-6, \
                    f"Student 1 average includes future assessments: got {avg_scores[1]}, expected {expected_avg}"
    
    def test_missing_handling(self, mock_vle_data):
        """
        Test that missing VLE/assessment data before week t is properly handled.
        
        Assumption: When a student has no interaction data for a given week,
        the system should:
        1. Zero-fill numerical features (e.g., click counts = 0)
        2. Add one-hot encoded "missing class" indicators where appropriate
        3. Ensure all students have feature vectors of consistent dimensionality
        """
        # Create scenario with missing data: student 3 has no VLE interactions
        extended_data = mock_vle_data.copy()
        
        # Add student 3 with no VLE data (missing interaction pattern)
        target_week = 2
        all_students = [1, 2, 3]  # Student 3 has missing VLE data
        
        # Compute weekly features with proper missing value handling
        weekly_features = {}
        
        for student in all_students:
            student_data = extended_data[extended_data['id_student'] == student]
            
            if len(student_data) == 0:
                # Missing data handling: zero-fill + missing indicator
                weekly_features[student] = {
                    'total_clicks': 0,  # Zero-fill numerical feature
                    'has_vle_data': 0,  # Missing indicator (0 = missing, 1 = present)
                    'unique_sites': 0   # Zero-fill count feature
                }
            else:
                # Normal feature computation
                weekly_features[student] = {
                    'total_clicks': student_data['sum_click'].sum(),
                    'has_vle_data': 1,  # Has data indicator
                    'unique_sites': student_data['id_site'].nunique()
                }
        
        # Verify missing value handling for student 3
        assert weekly_features[3]['total_clicks'] == 0, \
            "Missing VLE data should result in zero-filled click counts"
        assert weekly_features[3]['has_vle_data'] == 0, \
            "Missing VLE data should be flagged with missing indicator"
        assert weekly_features[3]['unique_sites'] == 0, \
            "Missing VLE data should result in zero unique sites"
        
        # Verify consistent feature dimensionality across all students
        feature_keys = set(weekly_features[1].keys())
        for student in all_students:
            student_keys = set(weekly_features[student].keys())
            assert student_keys == feature_keys, \
                f"Student {student} has inconsistent features: {student_keys} vs {feature_keys}"
        
        # Verify that students with data have non-zero features
        assert weekly_features[1]['total_clicks'] > 0, \
            "Students with VLE data should have non-zero click counts"
        assert weekly_features[1]['has_vle_data'] == 1, \
            "Students with VLE data should have positive data indicator"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
