%% Machine Learning-Based Motion Detection using Gaussian Mixture Models (GMM)
clc; clear; close all;

% Input video
videoFile = 'WhatsApp Video 2025-10-19 at 12.51.01 PM.mp4';
vidReader = VideoReader(videoFile);

% Create foreground detector (GMM-based)
foregroundDetector = vision.ForegroundDetector(...
    'NumGaussians', 3, ...         % background model complexity
    'NumTrainingFrames', 50, ...   % frames used to learn background
    'MinimumBackgroundRatio', 0.7);

% Blob analyzer to find moving objects
blobAnalyzer = vision.BlobAnalysis(...
    'BoundingBoxOutputPort', true, ...
    'AreaOutputPort', true, ...
    'CentroidOutputPort', true, ...
    'MinimumBlobArea', 400);

% Video player for visualization
videoPlayer = vision.VideoPlayer('Name', 'ML-Based Motion Detection');
videoPlayer.Position(3:4) = [650, 400];

disp('Detecting motion using machine learning (GMM)...');

while hasFrame(vidReader)
    frame = readFrame(vidReader);
    % Detect foreground using the learned model
    foregroundMask = step(foregroundDetector, frame);
    
    % Apply morphological cleaning
    filteredMask = imopen(foregroundMask, strel('rectangle', [3,3]));
    filteredMask = imclose(filteredMask, strel('rectangle', [15, 15]));
    filteredMask = imfill(filteredMask, 'holes');

    % Detect connected regions (moving objects)
    [areas, centroids, bboxes] = step(blobAnalyzer, filteredMask);

    % Annotate detections
    result = insertShape(frame, 'Rectangle', bboxes, 'Color', 'green', 'LineWidth', 2);
    result = insertMarker(result, centroids, 'x', 'Color', 'red', 'Size', 8);
    result = insertText(result, [10 10], sprintf('Objects Detected: %d', size(bboxes,1)), ...
        'FontSize', 16, 'BoxColor', 'black', 'TextColor', 'yellow');

    % Display output
    step(videoPlayer, result);
end

disp('Motion detection completed.');
release(videoPlayer);
