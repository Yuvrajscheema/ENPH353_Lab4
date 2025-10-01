# Answers to questions on lab

## How does sifting work

Sifting takes the referance image and keeps on gaussian blurring it to get new images
Then we take the differences of the blurs to find regions of interest which are distinct
WE can then map these regions onto the feed and see if we can detect enough of the features
The feautres work regardless of scale or orientation


## Why do we need the flann.kNN algorithm?

Flann is much faster and quickly maps neigbours of a point instead of trying just any point 
this improves the speed


## Why do we need the RANSAC algorithm?

We use ransac to remove outliers that would distort what our resulting homogrohpy
