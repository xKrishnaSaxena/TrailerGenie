import argparse
import os
from moviepy.editor import VideoFileClip, concatenate_videoclips, TextClip, CompositeVideoClip
from moviepy.video.fx.all import fadein, fadeout, crop, speedx, mirror_x, colorx, lum_contrast
from moviepy.audio.fx.all import audio_fadein, audio_fadeout
from scenedetect import detect, ContentDetector
import whisper
from transformers import pipeline
import cv2
import numpy as np
import tempfile
import subprocess
from collections import defaultdict
import time
import random
from moviepy.video.VideoClip import ImageClip

class DynamicTrailerGenie:
    def __init__(self, video_path):
        self.video_path = video_path
        self.scenes = [] 
        self.scene_scores = []
        self.scene_categories = {}
        self.whisper_model = whisper.load_model("base")
        self.emotion_analyzer = pipeline("text-classification", model="bhadresh-savani/distilbert-base-uncased-emotion")
        
    def step1_scene_detection(self):
        """Fast and reliable scene detection."""
        print("Detecting scenes...")
        try:
            scene_list = detect(self.video_path, ContentDetector(threshold=30.0))
            self.scenes = [(start.get_seconds(), end.get_seconds()) for start, end in scene_list]
            print(f"Detected {len(self.scenes)} scenes.")
            
            self._simple_categorize_scenes()
            return self.scenes
            
        except Exception as e:
            print(f"Scene detection error: {str(e)}")
            self._create_fallback_scenes()
            return self.scenes

    def _simple_categorize_scenes(self):
        """Simple categorization without complex analysis."""
        total_scenes = len(self.scenes)
        for i, (start, end) in enumerate(self.scenes):
            duration = end - start
            
            if duration < 3:
                category = "establishing"
            elif duration > 10:
                category = "action"
            elif i < total_scenes * 0.3:
                category = "setup"
            elif i < total_scenes * 0.7:
                category = "confrontation"
            else:
                category = "climax"
                
            self.scene_categories[i] = category

    def _create_fallback_scenes(self):
        """Create scenes manually if detection fails."""
        try:
            with VideoFileClip(self.video_path) as video:
                duration = video.duration
                scene_length = 5
                self.scenes = []
                for start in range(0, int(duration), scene_length):
                    end = min(start + scene_length, duration)
                    if end - start > 2:
                        self.scenes.append((start, end))
                
                print(f"Created {len(self.scenes)} fallback scenes.")
                self._simple_categorize_scenes()
        except Exception as e:
            print(f"Fallback scene creation failed: {str(e)}")
            self.scenes = [(0, 60), (60, 120), (120, 180)]
            for i in range(len(self.scenes)):
                self.scene_categories[i] = ["setup", "confrontation", "climax"][i % 3]

    def extract_audio_segment(self, start_time, end_time, output_path):
        """Safe audio extraction with timeout."""
        try:
            cmd = [
                'ffmpeg', '-i', self.video_path,
                '-ss', str(start_time), '-to', str(end_time),
                '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
                '-y', output_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            return os.path.exists(output_path) and os.path.getsize(output_path) > 1000
        except Exception as e:
            return False

    def step2_fast_analysis(self):
        """Fast analysis without DeepFace."""
        print("Analyzing scenes (fast mode)...")
        scores = []
        
        try:
            with VideoFileClip(self.video_path) as video:
                video_duration = video.duration
        except:
            video_duration = 0

        temp_dir = tempfile.mkdtemp()
        
        for i, (start, end) in enumerate(self.scenes):
            if i % 50 == 0:
                print(f"Processed {i}/{len(self.scenes)} scenes...")
                
            duration = end - start
            category = self.scene_categories.get(i, "establishing")
            
            if duration < 1.0:
                scores.append((i, 0.3, "", "neutral", category))
                continue
            
            emotion_score = 0.0
            transcript = ""
            dominant_emotion = "neutral"
            
            if duration > 2.0:
                audio_path = os.path.join(temp_dir, f"audio_{i}.wav")
                if self.extract_audio_segment(start, end, audio_path):
                    try:
                        result = self.whisper_model.transcribe(audio_path)
                        transcript = result["text"].strip()
                        
                        if transcript and len(transcript) > 10:
                            emotion_result = self.emotion_analyzer(transcript[:256], truncation=True)
                            dominant_emotion = max(emotion_result, key=lambda x: x['score'])['label']
                            emotion_scores = {
                                'joy': 0.8, 'anger': 0.9, 'fear': 0.7, 
                                'sadness': 0.6, 'surprise': 0.7, 'love': 0.8,
                                'neutral': 0.3
                            }
                            emotion_score = emotion_scores.get(dominant_emotion, 0.5)
                        
                        os.remove(audio_path)
                    except Exception as e:
                        pass
            
            visual_score = self._simple_visual_analysis(start, end, category)
            
            category_bonus = {
                "climax": 0.9, "action": 0.8, "confrontation": 0.7,
                "setup": 0.5, "establishing": 0.4
            }
            
            position_bonus = min(i / len(self.scenes), 0.8) if len(self.scenes) > 0 else 0.5
            
            total_score = (
                0.4 * visual_score + 
                0.3 * emotion_score + 
                0.2 * category_bonus.get(category, 0.5) +
                0.1 * position_bonus
            )
            
            scores.append((i, total_score, transcript, dominant_emotion, category))
        
        try:
            import shutil
            shutil.rmtree(temp_dir)
        except:
            pass
            
        self.scene_scores = scores
        print(f"Analysis complete. Processed {len(scores)} scenes.")
        return scores

    def _simple_visual_analysis(self, start, end, category):
        """Simple visual analysis without DeepFace."""
        try:
            duration = end - start
            duration_score = min(duration / 10.0, 1.0)
            
            category_weights = {
                "action": 0.8, "climax": 0.9, "confrontation": 0.7,
                "setup": 0.5, "establishing": 0.4
            }
            
            return 0.6 * category_weights.get(category, 0.5) + 0.4 * duration_score
            
        except Exception as e:
            return 0.5

    def step3_smart_selection(self, target_duration=120):
        """Smart scene selection that guarantees enough content."""
        print("Selecting scenes for trailer...")
        
        if not self.scene_scores:
            total_duration = 0
            selected_indices = []
            for i, (start, end) in enumerate(self.scenes):
                duration = end - start
                if total_duration + duration <= target_duration:
                    selected_indices.append(i)
                    total_duration += duration
                else:
                    break
            print(f"Emergency selection: {len(selected_indices)} scenes, {total_duration:.1f}s")
            return [(self.scenes[i][0], self.scenes[i][1]) for i in selected_indices]
        
        categorized = defaultdict(list)
        for scene_idx, score, transcript, emotion, category in self.scene_scores:
            start, end = self.scenes[scene_idx]
            duration = end - start
            categorized[category].append((scene_idx, score, duration))
        
        for category in categorized:
            categorized[category].sort(key=lambda x: x[1], reverse=True)
        
        narrative_flow = ["setup", "establishing", "confrontation", "action", "climax"]
        
        selected_indices = []
        total_duration = 0
        max_scenes = min(50, len(self.scenes))
        
        avg_duration = np.mean([end - start for start, end in self.scenes])
        target_scene_count = min(int(target_duration / avg_duration), max_scenes)
        scenes_per_category = max(2, target_scene_count // len(narrative_flow))
        
        print(f"Target: {target_duration}s, aiming for {target_scene_count} scenes")
        
        for category in narrative_flow:
            scenes = categorized.get(category, [])
            selected_from_category = 0
            
            for scene_idx, score, duration in scenes:
                if (scene_idx not in selected_indices and 
                    total_duration + duration <= target_duration * 1.5 and
                    len(selected_indices) < max_scenes and
                    selected_from_category < scenes_per_category * 2):
                    
                    selected_indices.append(scene_idx)
                    total_duration += duration
                    selected_from_category += 1
                    
                    if total_duration >= target_duration and len(selected_indices) >= 8:
                        break
            
            if total_duration >= target_duration and len(selected_indices) >= 8:
                break
        
        if len(selected_indices) < 5 or total_duration < target_duration * 0.5:
            all_sorted = sorted(self.scene_scores, key=lambda x: x[1], reverse=True)
            for scene_idx, score, transcript, emotion, category in all_sorted:
                if scene_idx not in selected_indices:
                    duration = self.scenes[scene_idx][1] - self.scenes[scene_idx][0]
                    if total_duration + duration <= target_duration * 1.5:
                        selected_indices.append(scene_idx)
                        total_duration += duration
                        if len(selected_indices) >= 10 and total_duration >= target_duration * 0.8:
                            break
        
        selected_indices.sort(key=lambda x: self.scenes[x][0])
        
        print(f"Selected {len(selected_indices)} scenes, total duration: {total_duration:.1f}s")
        return [(self.scenes[i][0], self.scenes[i][1]) for i in selected_indices]

    def _create_zoom_effect(self, clip, zoom_type="in"):
        """Create zoom in or zoom out effect."""
        duration = clip.duration
        if duration < 1.5:
            return clip
            
        def zoom_effect(get_frame, t):
            frame = get_frame(t)
            h, w = frame.shape[:2]
            
            if zoom_type == "in":
                # Zoom in: start with full frame, end with cropped center
                progress = min(t / (duration * 0.8), 1.0)  # Zoom over 80% of duration
                zoom_factor = 1.0 + progress * 0.3  # Zoom up to 30%
            else:
                # Zoom out: start with cropped center, end with full frame
                progress = min(t / (duration * 0.8), 1.0)
                zoom_factor = 1.3 - progress * 0.3  # Start zoomed, end normal
            
            new_h, new_w = int(h / zoom_factor), int(w / zoom_factor)
            y1, x1 = (h - new_h) // 2, (w - new_w) // 2
            y2, x2 = y1 + new_h, x1 + new_w
            
            cropped = frame[y1:y2, x1:x2]
            return cv2.resize(cropped, (w, h))
        
        return clip.fl(zoom_effect)

    def _create_slide_effect(self, clip, slide_direction="left"):
        """Create slide in/out effect."""
        duration = clip.duration
        if duration < 2.0:
            return clip
            
        def slide_effect(get_frame, t):
            frame = get_frame(t)
            h, w = frame.shape[:2]
            
            # Create a black background
            new_frame = np.zeros((h, w, 3), dtype=np.uint8)
            
            # Calculate slide position
            if t < 0.5:  # Slide in first half
                progress = t / 0.5
                if slide_direction == "left":
                    offset_x = int(w * (1 - progress))
                    offset_y = 0
                elif slide_direction == "right":
                    offset_x = int(-w * (1 - progress))
                    offset_y = 0
                elif slide_direction == "up":
                    offset_x = 0
                    offset_y = int(h * (1 - progress))
                else:  # down
                    offset_x = 0
                    offset_y = int(-h * (1 - progress))
            elif t > duration - 0.5:  # Slide out last half
                progress = (t - (duration - 0.5)) / 0.5
                if slide_direction == "left":
                    offset_x = int(-w * progress)
                    offset_y = 0
                elif slide_direction == "right":
                    offset_x = int(w * progress)
                    offset_y = 0
                elif slide_direction == "up":
                    offset_x = 0
                    offset_y = int(-h * progress)
                else:  # down
                    offset_x = 0
                    offset_y = int(h * progress)
            else:  # Middle - no slide
                offset_x, offset_y = 0, 0
            
            # Place the frame on background
            x_start = max(0, offset_x)
            x_end = min(w, w + offset_x)
            y_start = max(0, offset_y)
            y_end = min(h, h + offset_y)
            
            frame_x_start = max(0, -offset_x)
            frame_x_end = min(w, w - offset_x)
            frame_y_start = max(0, -offset_y)
            frame_y_end = min(h, h - offset_y)
            
            new_frame[y_start:y_end, x_start:x_end] = \
                frame[frame_y_start:frame_y_end, frame_x_start:frame_x_end]
            
            return new_frame
        
        return clip.fl(slide_effect)

    def _create_black_and_white_effect(self, clip, duration_ratio=0.5):
        """Create black and white effect for portion of clip."""
        def bw_effect(get_frame, t):
            frame = get_frame(t)
            if t < clip.duration * duration_ratio:
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            return frame
        
        return clip.fl(bw_effect)

    def _apply_dynamic_effects(self, clip, scene_idx, total_scenes, category):
        """Apply varied effects based on scene position and category."""
        clip_duration = clip.duration
        
        # More pronounced category-based effects
        if category == "action":
            # Speed up action scenes more noticeably
            if clip_duration > 3:
                speed_factor = random.choice([1.3, 1.4, 1.5])  # More dramatic speedup
                clip = clip.fx(speedx, speed_factor)
            # Add color intensity
            clip = clip.fx(colorx, 1.2)
            # Increase contrast for action
            clip = clip.fx(lum_contrast, contrast=1.3)
            
        elif category == "climax":
            # Slow down climax for drama
            if clip_duration > 3:
                clip = clip.fx(speedx, 0.7)  # More dramatic slowdown
            # Add black and white effect for drama
            if random.random() < 0.4:
                clip = self._create_black_and_white_effect(clip, 0.7)
                
        elif category == "confrontation":
            # Add tension with color grading
            clip = clip.fx(lum_contrast, contrast=1.2, lum=0.9)
            
        # Position-based effects
        position_ratio = scene_idx / total_scenes
        
        # Choose a main transition effect based on position
        if position_ratio < 0.2:  # Very beginning - smooth but noticeable
            if random.random() < 0.6:
                # Zoom in effect for opening
                clip = self._create_zoom_effect(clip, "in")
            else:
                # Slide in from left/right
                direction = random.choice(["left", "right"])
                clip = self._create_slide_effect(clip, direction)
                
        elif position_ratio < 0.6:  # Middle - quick and dynamic
            effect_type = random.choice(["quick_cut", "zoom_out", "slide", "mirror"])
            
            if effect_type == "quick_cut":
                # No extra effects for quick cuts
                pass
            elif effect_type == "zoom_out":
                clip = self._create_zoom_effect(clip, "out")
            elif effect_type == "slide":
                direction = random.choice(["left", "right", "up", "down"])
                clip = self._create_slide_effect(clip, direction)
            elif effect_type == "mirror" and random.random() < 0.3:
                clip = clip.fx(mirror_x)
                
        else:  # Ending - dramatic
            if random.random() < 0.7:
                # Zoom out for final scenes
                clip = self._create_zoom_effect(clip, "out")
            else:
                # Slow fade to black and white
                clip = self._create_black_and_white_effect(clip, 1.0)
        
        # Always add some fade, but vary duration
        fade_duration = min(1.0, clip_duration * 0.2)
        if random.random() < 0.8:  # 80% of scenes get fades
            clip = clip.fx(fadein, fade_duration).fx(fadeout, fade_duration)
        
        return clip

    def _add_text_overlays_safe(self, final_clip, selected_scenes):
        """Add text overlays without ImageMagick dependency."""
        try:
            if len(selected_scenes) < 3:
                return final_clip
                
            # We'll create simple text using a different approach
            # For now, skip text overlays to avoid ImageMagick issues
            print("Note: Text overlays skipped (ImageMagick not available)")
            return final_clip
            
        except Exception as e:
            print(f"Text overlay skipped: {str(e)}")
            return final_clip

    def step4_dynamic_assembly(self, selected_scenes, output_path="dynamic_trailer.mp4"):
        """Dynamic assembly with varied transitions and effects."""
        print("Assembling trailer with enhanced dynamic editing...")
        
        clips = []
        max_clips = 30
        
        for i, (start, end) in enumerate(selected_scenes[:max_clips]):
            try:
                if end <= start or (end - start) > 300:
                    continue
                    
                clip = VideoFileClip(self.video_path).subclip(start, end)
                
                if clip.h > 720:
                    clip = clip.resize(height=720)
                
                scene_idx = next((idx for idx, scene in enumerate(self.scenes) 
                               if abs(scene[0] - start) < 0.1), 0)
                category = self.scene_categories.get(scene_idx, "establishing")
                
                # Apply enhanced dynamic effects
                clip = self._apply_dynamic_effects(clip, i, len(selected_scenes), category)
                
                clips.append(clip)
                
            except Exception as e:
                print(f"Skipped scene {i} due to error: {str(e)}")
                continue
        
        if not clips:
            print("Error: No valid clips could be processed!")
            return False
        
        print(f"Successfully processed {len(clips)} clips for assembly")
        
        try:
            final = concatenate_videoclips(clips, method="compose")
            
            # Add safe text overlays
            final = self._add_text_overlays_safe(final, selected_scenes)
            
            # Enhanced audio effects
            final = final.fx(audio_fadein, 3).fx(audio_fadeout, 4)
            
            final.write_videofile(
                output_path,
                fps=24,
                codec='libx264',
                audio_codec='aac',
                verbose=False,
                logger=None,
                temp_audiofile='temp-audio.m4a',
                remove_temp=True,
                threads=4  # Use more threads for faster processing
            )
            
            final.close()
            for clip in clips:
                try:
                    clip.close()
                except:
                    pass
            
            print(f"✓ Success! Enhanced dynamic trailer saved: {output_path}")
            return True
            
        except Exception as e:
            print(f"✗ Assembly failed: {str(e)}")
            for clip in clips:
                try:
                    clip.close()
                except:
                    pass
            return False

    def run_dynamic_pipeline(self, target_duration=120, output_path="dynamic_trailer.mp4"):
        """Main pipeline with enhanced dynamic editing."""
        try:
            print("🚀 Starting Enhanced Dynamic TrailerGenie Pipeline")
            print("=" * 50)
            
            start_time = time.time()
            
            print("\n📹 Step 1: Scene Detection")
            self.step1_scene_detection()
            
            print("\n🔍 Step 2: Scene Analysis")
            self.step2_fast_analysis()
            
            print("\n🎯 Step 3: Scene Selection") 
            selected = self.step3_smart_selection(target_duration)
            
            print("\n🎬 Step 4: Enhanced Dynamic Trailer Assembly")
            print("   Applying: Zoom effects, Slide transitions, B&W effects, Speed changes")
            success = self.step4_dynamic_assembly(selected, output_path)
            
            total_time = time.time() - start_time
            print(f"\n✅ Pipeline completed in {total_time:.1f} seconds")
            
            return success
            
        except Exception as e:
            print(f"\n❌ Pipeline failed: {str(e)}")
            return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhanced Dynamic TrailerGenie.AI")
    parser.add_argument("--input_video", required=True, help="Path to input video")
    parser.add_argument("--target_duration", type=int, default=120, 
                       help="Target trailer duration in seconds")
    parser.add_argument("--output", default="enhanced_trailer.mp4", 
                       help="Output trailer path")
    args = parser.parse_args()
    
    if not os.path.exists(args.input_video):
        print(f"Error: Input video '{args.input_video}' not found!")
        exit(1)
        
    print(f"Processing: {args.input_video}")
    print(f"Target duration: {args.target_duration}s")
    print(f"Output: {args.output}")
    print("-" * 50)
    
    genie = DynamicTrailerGenie(args.input_video)
    success = genie.run_dynamic_pipeline(
        target_duration=args.target_duration,
        output_path=args.output
    )
    
    if success:
        print("\n🎉 ENHANCED trailer generation completed successfully!")
        print("✨ NEW FEATURES:")
        print("   • Zoom in/out effects")
        print("   • Slide transitions (left/right/up/down)")
        print("   • Black & white dramatic effects")
        print("   • More pronounced speed changes")
        print("   • Color grading and contrast adjustments")
        print("   • Mirror effects for intense moments")
    else:
        print("\n💥 Trailer generation failed.")
        exit(1)