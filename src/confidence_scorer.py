import numpy as np

class CareerConfidenceScorer:
    def __init__(self, model_weight=0.8):
        self.model_weight = model_weight
        self.education_map = {'High School': 0, 'Bachelor': 1, 'Master': 2, 'PhD': 3}
        
        # Define logical real-world profiles for our 8 careers
        self.career_profiles = {
            'Software Engineer': {
                'skills': {'Python', 'Java', 'SQL', 'Cloud Computing'},
                'interests': {'Technology'},
                'traits': {'analytical': 1.0},
                'min_edu': 1,  # Bachelor
                'min_exp': 0
            },
            'Data Scientist': {
                'skills': {'Python', 'SQL', 'Statistics', 'Machine Learning', 'Data Analysis'},
                'interests': {'Technology', 'Science'},
                'traits': {'analytical': 1.0},
                'min_edu': 2,  # Master
                'min_exp': 0
            },
            'Research Scientist': {
                'skills': {'Statistics', 'Data Analysis', 'Python', 'Creative Writing'},
                'interests': {'Science', 'Education'},
                'traits': {'analytical': 0.8, 'creative': 0.8},
                'min_edu': 2,  # Master
                'min_exp': 0
            },
            'UX Designer': {
                'skills': {'UI/UX', 'Creative Writing', 'Communication'},
                'interests': {'Arts', 'Technology'},
                'traits': {'creative': 1.0},
                'min_edu': 1,  # Bachelor
                'min_exp': 0
            },
            'Product Manager': {
                'skills': {'Project Management', 'Leadership', 'Business Strategy', 'Communication'},
                'interests': {'Management', 'Business', 'Technology'},
                'traits': {'social': 0.8, 'analytical': 0.6},
                'min_edu': 1,  # Bachelor
                'min_exp': 3
            },
            'Marketing Specialist': {
                'skills': {'Communication', 'Creative Writing', 'Excel'},
                'interests': {'Business', 'Arts'},
                'traits': {'social': 0.8, 'creative': 0.8},
                'min_edu': 1,  # Bachelor
                'min_exp': 1
            },
            'Business Analyst': {
                'skills': {'Excel', 'SQL', 'Business Strategy', 'Data Analysis', 'Project Management'},
                'interests': {'Business', 'Management'},
                'traits': {'analytical': 0.7, 'social': 0.7},
                'min_edu': 1,  # Bachelor
                'min_exp': 1
            },
            'Financial Analyst': {
                'skills': {'Excel', 'Statistics', 'Data Analysis', 'Business Strategy'},
                'interests': {'Business'},
                'traits': {'analytical': 1.0},
                'min_edu': 1,  # Bachelor
                'min_exp': 1
            }
        }
        
    def compute_confidence(self, user_profile, model_probabilities):
        """
        Blends the ML model probabilities with logical profile matching scores.
        """
        user_skills = set(user_profile.get('skills', []))
        user_interests = set(user_profile.get('interests', []))
        user_edu = self.education_map.get(user_profile.get('education', 'Bachelor'), 1)
        user_exp = float(user_profile.get('experience', 0.0))
        
        analytical = float(user_profile.get('analytical', 0.5))
        creative = float(user_profile.get('creative', 0.5))
        social = float(user_profile.get('social', 0.5))
        traits_dict = {'analytical': analytical, 'creative': creative, 'social': social}
        
        blended_scores = {}
        for career, prof in self.career_profiles.items():
            # 1. Skill Match Score
            skill_score = len(user_skills.intersection(prof['skills'])) / len(prof['skills']) if len(prof['skills']) > 0 else 0.0
            
            # 2. Interest Match Score
            interest_score = len(user_interests.intersection(prof['interests'])) / len(prof['interests']) if len(prof['interests']) > 0 else 0.0
            
            # 3. Personality Trait Match Score
            trait_score = 0.0
            total_w = sum(prof['traits'].values())
            for trait, w in prof['traits'].items():
                trait_score += traits_dict.get(trait, 0.5) * w
            trait_score /= total_w if total_w > 0 else 1.0
            
            # 4. Education Match
            edu_score = 1.0 if user_edu >= prof['min_edu'] else 0.5
            
            # 5. Experience Match
            if prof['min_exp'] > 0:
                exp_score = min(1.0, user_exp / prof['min_exp'])
            else:
                exp_score = 1.0
                
            # Compute heuristic matching score (average of the 5 components)
            heuristic_score = (skill_score + interest_score + trait_score + edu_score + exp_score) / 5.0
            
            # Retrieve probability from model (default to base rate if missing)
            model_prob = model_probabilities.get(career, 0.125)
            
            # Blend
            blended = (self.model_weight * model_prob) + ((1.0 - self.model_weight) * heuristic_score)
            blended_scores[career] = blended
            
        # Sort and return as list of dicts with 'title' and 'confidence'
        sorted_careers = sorted(blended_scores.items(), key=lambda x: x[1], reverse=True)[:5]
        
        # Normalize and round top 5 scores so they sum to exactly 100%
        raw_sum = sum([item[1] for item in sorted_careers])
        
        results = []
        int_scores = []
        for career_name, score in sorted_careers:
            pct = (score / raw_sum) * 100.0 if raw_sum > 0 else 20.0
            int_scores.append(int(round(pct)))
            results.append({
                'title': career_name,
                'confidence': 0  # Placeholder
            })
            
        # Handle rounding errors to ensure sum is exactly 100
        diff = 100 - sum(int_scores)
        if diff != 0 and len(int_scores) > 0:
            int_scores[0] += diff
            
        for i in range(len(results)):
            results[i]['confidence'] = int(int_scores[i])
            
        return results
