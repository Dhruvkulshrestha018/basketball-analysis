from utils import read_video, save_video
from trackers import PlayerTracker
from trackers import PlayerTracker, BallTracker
from drawers import (
      PlayerTracksDrawer,
        BallTracksDrawer
)
from team_assigner.team_assigner import TeamAssigner

def main():
   
    
    #read Video
    video_frames = read_video("input_videos/video_1.mp4")

    #initialize tracker
    player_tracker = PlayerTracker("models/player_tracker.pt")
    ball_tracker = BallTracker("models/ball_detector_model.pt")

    #run tracks
    player_tracks = player_tracker.get_object_tracks(video_frames,
                                                     read_from_stub=True,
                                                     stub_path="stubs/player_tracks_stubs.pkl"
                                                    )


    ball_tracks = ball_tracker.get_object_tracks(video_frames,
                                                 read_from_stub=True,
                                                 stub_path="stubs/ball_tracks_stubs.pkl"
                                                )

    #remove wrong ball detections
    ball_tracks = ball_tracker.remove_wrong_detections(ball_tracks)
    #interpolate ball tracks
    ball_tracks = ball_tracker.ball_interpolate(ball_tracks)

    #assign teams to players
    team_assigner = TeamAssigner()
    player_assignment = team_assigner.get_player_teams_across_frames(video_frames,
                                                                player_tracks,
                                                                read_from_stub=True,
                                                                stub_path="stubs/player_team_stub.pkl"
                                                               )
    


    #draw output
    #initialize drawers
    player_tracks_drawer = PlayerTracksDrawer()
    ball_tracks_drawer = BallTracksDrawer()

    #draw object tracks
    output_video_frames = player_tracks_drawer.draw(video_frames,
                                                    player_tracks,
                                                    player_assignment
                                                    )
    
    output_video_frames = ball_tracks_drawer.draw(output_video_frames, ball_tracks)
    
    #save video
    save_video(output_video_frames, "output_videos/video_2.avi")


if __name__ == "__main__":
        main()