import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

class CareerFeaturePipeline(BaseEstimator, TransformerMixin):
    def __init__(self):
        # Define static lists to ensure consistent column ordering at inference time
        self.skills_list = [
            'Statistics', 'Cloud Computing', 'SQL', 'Java', 'Business Strategy', 
            'Excel', 'Creative Writing', 'Communication', 'Data Analysis', 
            'Machine Learning', 'Python', 'UI/UX', 'Leadership', 'Project Management'
        ]
        self.interests_list = [
            'Arts', 'Management', 'Business', 'Health', 'Technology', 
            'Education', 'Science', 'Sports'
        ]
        self.education_map = {
            'High School': 0,
            'Bachelor': 1,
            'Master': 2,
            'PhD': 3
        }
        
        # Skill clusters
        self.tech_skills = {
            'Python', 'SQL', 'Machine Learning', 'Data Analysis', 
            'Statistics', 'Cloud Computing', 'Java', 'UI/UX'
        }
        self.soft_skills = {
            'Communication', 'Leadership', 'Project Management', 
            'Business Strategy', 'Creative Writing', 'Excel'
        }
        
        # Interest profiles
        self.interest_profiles = {
            'tech': {'Technology', 'Science'},
            'creative': {'Arts'},
            'business': {'Management', 'Business'},
            'social': {'Health', 'Education', 'Sports'}
        }
        
        self.scaler_traits = StandardScaler()
        self.scaler_experience = StandardScaler()
        self.feature_names = []
        
    def fit(self, X, y=None):
        traits = X[['analytical', 'creative', 'social']]
        self.scaler_traits.fit(traits)
        
        exp = X[['experience']]
        self.scaler_experience.fit(exp)
        
        # Initialize feature names by transforming a small mock sample
        mock_transformed = self._transform_internal(X.iloc[:2])
        self.feature_names = list(mock_transformed.columns)
        return self
        
    def transform(self, X):
        transformed = self._transform_internal(X)
        # Reorder to ensure alignment with fitted feature names
        return transformed[self.feature_names]

    def _transform_internal(self, X):
        df = X.copy()
        
        # 1. Parse comma-separated list columns
        def parse_comma_separated(val):
            if pd.isna(val):
                return set()
            if isinstance(val, list) or isinstance(val, set):
                return {str(item).strip() for item in val}
            return {item.strip() for item in str(val).split(',')}
            
        skills_parsed = df['skills'].apply(parse_comma_separated)
        
        # Skill indicators
        for skill in self.skills_list:
            col_name = f'skill_{skill.lower().replace(" ", "_").replace("/", "_")}'
            df[col_name] = skills_parsed.apply(lambda x: 1.0 if skill in x else 0.0)
            
        # Skill ratios
        total_skills_count = skills_parsed.apply(len)
        tech_skills_count = skills_parsed.apply(lambda s: len(s.intersection(self.tech_skills)))
        soft_skills_count = skills_parsed.apply(lambda s: len(s.intersection(self.soft_skills)))
        
        df['tech_skills_ratio'] = np.where(total_skills_count > 0, tech_skills_count / total_skills_count, 0.0)
        df['soft_skills_ratio'] = np.where(total_skills_count > 0, soft_skills_count / total_skills_count, 0.0)
        df['total_skills_count'] = total_skills_count.astype(float)
        
        # 2. Parse interests
        interests_parsed = df['interests'].apply(parse_comma_separated)
        
        # Interest indicators
        for interest in self.interests_list:
            col_name = f'interest_{interest.lower().replace(" ", "_")}'
            df[col_name] = interests_parsed.apply(lambda x: 1.0 if interest in x else 0.0)
            
        # Interest profile densities
        total_interests_count = interests_parsed.apply(len)
        for profile, profile_items in self.interest_profiles.items():
            count = interests_parsed.apply(lambda s: len(s.intersection(profile_items)))
            df[f'interest_{profile}_density'] = np.where(total_interests_count > 0, count / total_interests_count, 0.0)
        df['total_interests_count'] = total_interests_count.astype(float)
        
        # 3. Traits normalization
        traits_scaled = self.scaler_traits.transform(df[['analytical', 'creative', 'social']])
        df['analytical_scaled'] = traits_scaled[:, 0]
        df['creative_scaled'] = traits_scaled[:, 1]
        df['social_scaled'] = traits_scaled[:, 2]
        
        # 4. Education encoding
        df['education_encoded'] = df['education'].map(self.education_map).fillna(1.0).astype(float)
        
        # 5. Experience scaling
        df['experience_scaled'] = self.scaler_experience.transform(df[['experience']])[:, 0]
        
        # Drop raw columns
        cols_to_drop = ['user_id', 'skills', 'interests', 'analytical', 'creative', 'social', 'education', 'experience', 'target_careers']
        cols_to_drop = [c for c in cols_to_drop if c in df.columns]
        
        return df.drop(columns=cols_to_drop)
