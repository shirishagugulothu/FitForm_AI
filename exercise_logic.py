import numpy as np
from datetime import datetime

class ExerciseTracker:
    def __init__(self):
        self.reset_session()
        # Add detection confidence tracking
        self.exercise_detection_buffer = []
        self.detection_buffer_size = 5
        
    def reset_session(self):
        """Reset all tracking variables"""
        self.squat_counter = 0
        self.pushup_counter = 0
        self.lunge_counter = 0
        
        self.squat_stage = "up"
        self.pushup_stage = "up"
        self.lunge_stage = "standing"
        
        self.current_exercise = None
        self.feedback_message = "Stand in view"
        self.form_score = 0
        
        self.rep_history = []
        self.exercise_detection_buffer = []
        
    def detect_exercise(self, angles, coords):
        """Auto-detect which exercise is being performed - IMPROVED"""
        # Check visibility of key landmarks
        left_wrist_vis = coords['left_wrist'][2]
        right_wrist_vis = coords['right_wrist'][2]
        left_knee_vis = coords['left_knee'][2]
        right_knee_vis = coords['right_knee'][2]
        
        avg_elbow = (angles['left_elbow'] + angles['right_elbow']) / 2
        avg_knee = (angles['left_knee'] + angles['right_knee']) / 2
        avg_hip = (angles['left_hip'] + angles['right_hip']) / 2
        
        detected_exercise = None
        
        # Push-up detection: wrists visible, elbows bent, body horizontal
        if left_wrist_vis > 0.5 and right_wrist_vis > 0.5:
            wrist_y = (coords['left_wrist'][1] + coords['right_wrist'][1]) / 2
            shoulder_y = (coords['left_shoulder'][1] + coords['right_shoulder'][1]) / 2
            hip_y = (coords['left_hip'][1] + coords['right_hip'][1]) / 2
            
            # Check if body is relatively horizontal (push-up position)
            body_horizontal = abs(shoulder_y - hip_y) < 100
            hands_below_shoulders = wrist_y > shoulder_y - 100
            
            if body_horizontal and hands_below_shoulders and avg_elbow < 170:
                detected_exercise = "pushup"
        
        # Squat detection - IMPROVED: More reliable squat detection
        # Key indicators: upright torso, both knees bending symmetrically, vertical movement
        if detected_exercise is None:  # Only check if not already detected as pushup
            knee_diff = abs(angles['left_knee'] - angles['right_knee'])
            
            # Check if person is relatively upright (not horizontal like pushup)
            shoulder_y = (coords['left_shoulder'][1] + coords['right_shoulder'][1]) / 2
            hip_y = (coords['left_hip'][1] + coords['right_hip'][1]) / 2
            is_upright = abs(shoulder_y - hip_y) < 200  # Vertical body alignment
            
            # Both knees should be bending similarly
            knees_similar = knee_diff < 25
            
            # At least some knee bend (not just standing)
            knees_bending = avg_knee < 170
            
            # Hip angle should be relatively open (upright posture)
            upright_posture = avg_hip > 130
            
            # Feet should be visible and grounded
            feet_visible = coords['left_ankle'][2] > 0.5 and coords['right_ankle'][2] > 0.5
            
            if is_upright and knees_similar and knees_bending and upright_posture and feet_visible:
                detected_exercise = "squat"
        
        # Lunge detection: asymmetric knee angles
        if detected_exercise is None:  # Only if not detected as other exercises
            if left_knee_vis > 0.5 and right_knee_vis > 0.5:
                knee_diff = abs(angles['left_knee'] - angles['right_knee'])
                
                # One knee significantly more bent than the other
                asymmetric_knees = knee_diff > 35
                one_knee_bent = min(angles['left_knee'], angles['right_knee']) < 120
                
                # Relatively upright torso
                upright_lunge = avg_hip > 130
                
                if asymmetric_knees and one_knee_bent and upright_lunge:
                    detected_exercise = "lunge"
        
        # Use buffering for stable detection
        self.exercise_detection_buffer.append(detected_exercise)
        if len(self.exercise_detection_buffer) > self.detection_buffer_size:
            self.exercise_detection_buffer.pop(0)
        
        # Return most common detection in buffer
        if self.exercise_detection_buffer:
            # Count occurrences, ignore None values
            valid_detections = [e for e in self.exercise_detection_buffer if e is not None]
            if valid_detections:
                from collections import Counter
                most_common = Counter(valid_detections).most_common(1)
                if most_common and most_common[0][1] >= 3:  # Need at least 3 consistent frames
                    return most_common[0][0]
        
        return None
    
    def track_squat(self, angles, coords):
        """Track squat exercise - IMPROVED"""
        avg_knee = (angles['left_knee'] + angles['right_knee']) / 2
        avg_hip = (angles['left_hip'] + angles['right_hip']) / 2
        
        # Count reps with better thresholds
        if avg_knee > 160 and self.squat_stage == "down":
            self.squat_counter += 1
            self.squat_stage = "up"
            self.rep_history.append({
                'exercise': 'squat',
                'rep': self.squat_counter,
                'score': self.form_score,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
        
        # Consider going down when knees bend significantly
        if avg_knee < 110 and self.squat_stage == "up":
            self.squat_stage = "down"
        
        # Form scoring and feedback
        score = 100
        feedback = []
        
        # Check depth - proper squat should have knees around 90 degrees or less
        if self.squat_stage == "down":
            if avg_knee > 130:
                score -= 25
                feedback.append("Go deeper")
            elif avg_knee > 110:
                score -= 10
                feedback.append("Go slightly deeper")
        
        # Check knee alignment
        knee_diff = abs(angles['left_knee'] - angles['right_knee'])
        if knee_diff > 20:
            score -= 15
            feedback.append("Keep knees aligned")
        
        # Check back straightness
        if avg_hip < 130:
            score -= 25
            feedback.append("Keep back straight")
        
        # Check knee-ankle alignment (knees shouldn't go too far forward)
        left_knee_x = coords['left_knee'][0]
        left_ankle_x = coords['left_ankle'][0]
        right_knee_x = coords['right_knee'][0]
        right_ankle_x = coords['right_ankle'][0]
        
        avg_knee_forward = (abs(left_knee_x - left_ankle_x) + abs(right_knee_x - right_ankle_x)) / 2
        if avg_knee_forward > 80:
            score -= 20
            feedback.append("Don't let knees pass toes")
        
        # Check if standing too upright when should be squatting
        if avg_knee > 150 and self.squat_stage == "down":
            feedback.append("Bend your knees more")
        
        self.form_score = max(0, score)
        self.feedback_message = " | ".join(feedback) if feedback else "Good form!"
        
        return self.squat_counter, self.form_score, self.feedback_message
    
    def track_pushup(self, angles, coords):
        """Track push-up exercise"""
        avg_elbow = (angles['left_elbow'] + angles['right_elbow']) / 2
        
        # Count reps
        if avg_elbow > 160 and self.pushup_stage == "down":
            self.pushup_counter += 1
            self.pushup_stage = "up"
            self.rep_history.append({
                'exercise': 'pushup',
                'rep': self.pushup_counter,
                'score': self.form_score,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
        
        if avg_elbow < 90 and self.pushup_stage == "up":
            self.pushup_stage = "down"
        
        # Form scoring and feedback
        score = 100
        feedback = []
        
        # Check depth
        if avg_elbow > 100 and self.pushup_stage == "down":
            score -= 25
            feedback.append("Go lower - 90° elbows")
        
        # Check elbow alignment
        elbow_diff = abs(angles['left_elbow'] - angles['right_elbow'])
        if elbow_diff > 20:
            score -= 15
            feedback.append("Keep elbows even")
        
        # Check body alignment (straight back)
        shoulder_y = (coords['left_shoulder'][1] + coords['right_shoulder'][1]) / 2
        hip_y = (coords['left_hip'][1] + coords['right_hip'][1]) / 2
        knee_y = (coords['left_knee'][1] + coords['right_knee'][1]) / 2
        
        body_alignment = abs((hip_y - shoulder_y) - (knee_y - hip_y))
        if body_alignment > 50:
            score -= 20
            feedback.append("Keep body straight")
        
        self.form_score = max(0, score)
        self.feedback_message = " | ".join(feedback) if feedback else "Perfect form!"
        
        return self.pushup_counter, self.form_score, self.feedback_message
    
    def track_lunge(self, angles, coords):
        """Track lunge exercise"""
        # Determine which leg is forward (more bent)
        if angles['left_knee'] < angles['right_knee']:
            front_knee = angles['left_knee']
            back_knee = angles['right_knee']
            front_hip = angles['left_hip']
            active_leg = "left"
        else:
            front_knee = angles['right_knee']
            back_knee = angles['left_knee']
            front_hip = angles['right_hip']
            active_leg = "right"
        
        # Count reps
        if self.lunge_stage == "standing" and front_knee < 100:
            self.lunge_stage = "down"
        
        if self.lunge_stage == "down" and front_knee > 150:
            self.lunge_counter += 1
            self.lunge_stage = "standing"
            self.rep_history.append({
                'exercise': 'lunge',
                'rep': self.lunge_counter,
                'score': self.form_score,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
        
        # Form scoring and feedback
        score = 100
        feedback = []
        
        # Check front knee depth
        if front_knee > 110 and self.lunge_stage == "down":
            score -= 20
            feedback.append("Bend front knee more")
        
        # Check back knee
        if back_knee > 140 and self.lunge_stage == "down":
            score -= 15
            feedback.append("Lower back knee")
        
        # Check torso upright
        if front_hip < 150:
            score -= 25
            feedback.append("Keep torso upright")
        
        # Check knee alignment
        if active_leg == "left":
            knee_x = coords['left_knee'][0]
            ankle_x = coords['left_ankle'][0]
        else:
            knee_x = coords['right_knee'][0]
            ankle_x = coords['right_ankle'][0]
        
        if abs(knee_x - ankle_x) > 80:
            score -= 20
            feedback.append("Front knee over ankle")
        
        self.form_score = max(0, score)
        self.feedback_message = " | ".join(feedback) if feedback else "Great form!"
        
        return self.lunge_counter, self.form_score, self.feedback_message
    
    def process_frame(self, angles, coords, manual_exercise=None):
        """Process a single frame and update exercise tracking"""
        if manual_exercise:
            self.current_exercise = manual_exercise
        else:
            detected = self.detect_exercise(angles, coords)
            if detected:
                self.current_exercise = detected
        
        if self.current_exercise == "squat":
            return self.track_squat(angles, coords)
        elif self.current_exercise == "pushup":
            return self.track_pushup(angles, coords)
        elif self.current_exercise == "lunge":
            return self.track_lunge(angles, coords)
        else:
            self.feedback_message = "No exercise detected"
            return 0, 0, self.feedback_message
    
    def get_total_reps(self):
        """Get total rep count across all exercises"""
        return self.squat_counter + self.pushup_counter + self.lunge_counter
    
    def get_session_stats(self):
        """Get session statistics"""
        return {
            'squats': self.squat_counter,
            'pushups': self.pushup_counter,
            'lunges': self.lunge_counter,
            'total': self.get_total_reps(),
            'avg_score': np.mean([r['score'] for r in self.rep_history]) if self.rep_history else 0
        }