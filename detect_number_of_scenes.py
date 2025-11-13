import argparse
import os
from moviepy.editor import VideoFileClip
from scenedetect import detect, ContentDetector


class TrailerGenie:
    def __init__(self, video_path):
        self.video_path = video_path
        self.scenes = [] 


    def step1_scene_detection(self):
        """Detect scenes using PySceneDetect."""
        video = VideoFileClip(self.video_path)
        duration = video.duration
        video.close()
        scene_list = detect(self.video_path, ContentDetector(threshold=30.0))
        self.scenes = [(start.get_seconds(), end.get_seconds()) for start, end in scene_list]
        print(f"Detected {len(self.scenes)} scenes.")
        return self.scenes

    def run_pipeline(self):
        try:
            print("Step 1: Scene Detection")
            self.step1_scene_detection()
        except Exception as e:
            print(f"Pipeline error: {str(e)}")
            raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TrailerGenie.AI POC")
    parser.add_argument("--input_video", required=True, help="Path to input video")
    args = parser.parse_args()
    
    if not os.path.exists(args.input_video):
        print(f"Error: Input video '{args.input_video}' not found!")
        exit(1)
        
    genie = TrailerGenie(args.input_video)
    genie.run_pipeline()