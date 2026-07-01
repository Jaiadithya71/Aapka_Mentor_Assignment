import numpy as np
import pandas as pd

class CareerConfidenceScorer:
    def __init__(self, model_weight=0.8):
        self.model_weight = model_weight
        self.careers = [
            'Business Analyst', 'Research Scientist', 'Data Scientist', 
            'Product Manager', 'UX Designer', 'Marketing Specialist', 
            'Software Engineer', 'Financial Analyst'
        ]
        
    def calculate_heuristic_score(self, user_profile, career):
        """
        Calculates a feature-based heuristic score between -0.25 and 0.25 
        indicating how well the user fits a specific career path.
        """
        score = 0.0
        
        # Parse skills and interests as sets for easy lookup
        skills = user_profile.get('skills', [])
        if isinstance(skills, str):
            skills = {s.strip() for s in skills.split(',') if s.strip()}
        else:
            skills = {str(s).strip() for s in skills}
            
        interests = user_profile.get('interests', [])
        if isinstance(interests, str):
            interests = {i.strip() for i in interests.split(',') if i.strip()}
        else:
            interests = {str(i).strip() for i in interests}
            
        # Personality traits (ensure they are floats between 0 and 1)
        analytical = float(user_profile.get('analytical', 0.5))
        creative = float(user_profile.get('creative', 0.5))
        social = float(user_profile.get('social', 0.5))
        
        # Education and experience
        education = str(user_profile.get('education', 'Bachelor')).strip()
        experience = float(user_profile.get('experience', 0))
        
        if career == 'Software Engineer':
            # Skills check
            if 'Java' in skills or 'Python' in skills:
                score += 0.05
            if 'Cloud Computing' in skills:
                score += 0.05
            # Interest check
            if 'Technology' in interests:
                score += 0.05
            # Personality
            if analytical > 0.7:
                score += 0.05
            # Education penalty/bonus
            if education == 'High School':
                score -= 0.10
            elif education in ['Master', 'PhD']:
                score += 0.05
                
        elif career == 'Data Scientist':
            # Skills check
            if 'Python' in skills or 'Machine Learning' in skills:
                score += 0.05
            if 'SQL' in skills or 'Statistics' in skills:
                score += 0.05
            # Interest check
            if 'Technology' in interests or 'Science' in interests:
                score += 0.05
            # Personality
            if analytical > 0.7:
                score += 0.05
            # Education penalty/bonus
            if education == 'High School':
                score -= 0.15
            elif education == 'PhD':
                score += 0.10
            elif education == 'Master':
                score += 0.05
                
        elif career == 'Research Scientist':
            # Education is critical
            if education == 'PhD':
                score += 0.15
            elif education == 'Master':
                score += 0.05
            elif education == 'High School':
                score -= 0.20
            elif education == 'Bachelor':
                score -= 0.10
            # Skills
            if 'Statistics' in skills or 'Data Analysis' in skills:
                score += 0.05
            # Interest
            if 'Science' in interests or 'Education' in interests:
                score += 0.05
            # Personality
            if analytical > 0.7 and creative > 0.6:
                score += 0.05
                
        elif career == 'UX Designer':
            # Skills
            if 'UI/UX' in skills:
                score += 0.10
            if 'Creative Writing' in skills or 'Communication' in skills:
                score += 0.05
            # Interest
            if 'Arts' in interests or 'Technology' in interests:
                score += 0.05
            # Personality
            if creative > 0.7:
                score += 0.05
                
        elif career == 'Product Manager':
            # Skills
            if 'Leadership' in skills or 'Project Management' in skills:
                score += 0.05
            if 'Communication' in skills or 'Business Strategy' in skills:
                score += 0.05
            # Interest
            if 'Management' in interests or 'Business' in interests:
                score += 0.05
            # Experience (Management positions require experience)
            if experience >= 5:
                score += 0.10
            elif experience < 2:
                score -= 0.10
                
        elif career == 'Marketing Specialist':
            # Skills
            if 'Communication' in skills or 'Creative Writing' in skills:
                score += 0.10
            # Interest
            if 'Business' in interests or 'Arts' in interests:
                score += 0.05
            # Personality
            if social > 0.7 or creative > 0.7:
                score += 0.05
            # Experience
            if experience >= 3:
                score += 0.05
                
        elif career == 'Business Analyst':
            # Skills
            if 'Excel' in skills or 'SQL' in skills:
                score += 0.05
            if 'Project Management' in skills or 'Business Strategy' in skills:
                score += 0.05
            # Interest
            if 'Business' in interests or 'Management' in interests:
                score += 0.05
            # Personality
            if analytical > 0.6 and social > 0.6:
                score += 0.05
                
        elif career == 'Financial Analyst':
            # Skills
            if 'Excel' in skills or 'Statistics' in skills:
                score += 0.10
            if 'Business Strategy' in skills:
                score += 0.05
            # Interest
            if 'Business' in interests:
                score += 0.05
            # Personality
            if analytical > 0.7:
                score += 0.05
                
        # Clip score between -0.25 and 0.25
        return np.clip(score, -0.25, 0.25)
        
    def compute_confidence(self, user_profile, model_probabilities):
        """
        Combines model probabilities with heuristics, selects top 5, 
        and normalizes them to sum to 100%.
        
        Args:
            user_profile: dict with raw features ('skills', 'interests', 'analytical', etc.)
            model_probabilities: dict mapping career -> float probability (0 to 1)
        """
        scores = {}
        for career in self.careers:
            p_model = model_probabilities.get(career, 0.0)
            h_score = self.calculate_heuristic_score(user_profile, career)
            
            # Combine model probability (weight e.g. 0.8) and heuristic (weight 0.2)
            raw_score = self.model_weight * p_model + (1.0 - self.model_weight) * h_score
            # Make sure it doesn't go below a small positive value
            scores[career] = max(0.01, raw_score)
            
        # Rank and get top 5
        sorted_careers = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:5]
        top_careers = [item[0] for item in sorted_careers]
        top_raw_scores = np.array([item[1] for item in sorted_careers])
        
        # Apply a shift-and-scale normalization to make confidence scores more dynamic
        # while strictly summing to 100%
        min_val = np.min(top_raw_scores)
        # Shift scores by subtracting a fraction of the minimum score to amplify differences
        shifted_scores = top_raw_scores - (min_val * 0.90)
        
        sum_scores = np.sum(shifted_scores)
        if sum_scores > 0:
            top_normalized = shifted_scores / sum_scores
        else:
            top_normalized = np.ones(5) / 5.0
            
        # Convert to integer percentages
        confidences = [int(round(s * 100)) for s in top_normalized]
        
        # Ensure they sum to exactly 100%
        diff = 100 - sum(confidences)
        if diff != 0:
            # Distribute diff to the first (highest score) career
            confidences[0] += diff
            
        results = []
        for idx, career in enumerate(top_careers):
            results.append({
                'title': career,
                'confidence': confidences[idx]
            })
            
        return results
