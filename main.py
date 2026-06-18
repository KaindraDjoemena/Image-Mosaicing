import cv2
import numpy as np
from matplotlib import pyplot as plt
import math
import glob


def compute_homography(image1, image2):
    """
    Computes the homography matrix between two images using SIFT features.
    """

    # Use standard SIFT
    try:
        sift = cv2.SIFT_create(edgeThreshold=10, sigma=1.5, contrastThreshold=0.08)
    except AttributeError:
        sift = cv2.xfeatures2d.SIFT_create(edgeThreshold=10, sigma=1.5, contrastThreshold=0.08)
        
    # Convert to grayscale to save massive amounts of RAM during SIFT
    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGRA2GRAY) if image1.shape[-1] == 4 else cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGRA2GRAY) if image2.shape[-1] == 4 else cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    
    if des1 is None or des2 is None:
        print("Not enough features found!")
        return np.eye(3)

    # Brute force matching
    bf = cv2.BFMatcher()  
    matches = bf.knnMatch(des1, trainDescriptors=des2, k=2)
    good_matches = []
    
    for match in matches:
        if len(match) == 2:
            m, n = match
            if m.distance < 0.75 * n.distance: # Lowe's Ratio
                good_matches.append(m)
            
    if len(good_matches) > 4:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    else:
        H = np.eye(3)
        
    return H if H is not None else np.eye(3)

def warp_image(image, H):
    """
    Warps an image using a homography matrix.
    """

    if image.shape[-1] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    
    h, w = image.shape[:2]
    
    # Find the minimum and maximum of x and y for the new image
    p = np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1]])
    p_prime = np.dot(H, p)
    yrow = p_prime[1] / p_prime[2]
    xrow = p_prime[0] / p_prime[2]
    ymin, xmin, ymax, xmax = min(yrow), min(xrow), max(yrow), max(xrow)
    
    # Create a new matrix that removes the offset
    new_mat = np.array([[1, 0, -1 * xmin], [0, 1, -1 * ymin], [0, 0, 1]])
    H_offset = np.dot(new_mat, H)
    
    # Compute height and width of the new image frame
    width, height = int(round(xmax - xmin)), int(round(ymax - ymin))
    
    # Prevent memory explosion from completely failed homographies
    if width > 10000 or height > 10000:
        print("Warning: Homography produced excessively large dimensions. Fallback triggered.")
        return image, (0, 0)
        
    size = (width, height)
    warped = cv2.warpPerspective(src=image, M=H_offset, dsize=size)
    return warped, (int(xmin), int(ymin))

def cylindrical_warp_image(img, H):
    """
    Creates a cylindrical warp of an input image given a homography matrix.
    """

    h, w = img.shape[:2]
    
    y_i, x_i = np.indices((h, w)) 
    X = np.stack([x_i, y_i, np.ones_like(x_i)], axis=-1).reshape(h*w, 3)
    
    Hinv = np.linalg.inv(H)
    X = Hinv.dot(X.T).T 
    
    A = np.stack([np.sin(X[:,0]), X[:,1], np.cos(X[:,0])], axis=-1).reshape(w*h, 3)
    B = H.dot(A.T).T 
    B = B[:,:-1] / B[:,[-1]] 
    
    B[(B[:,0] < 0) | (B[:,0] >= w) | (B[:,1] < 0) | (B[:,1] >= h)] = -1
    B = B.reshape(h, w, -1)
    
    img_rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA) if img.shape[-1] == 3 else img
    return cv2.remap(img_rgba, B[:,:,0].astype(np.float32), 
                     B[:,:,1].astype(np.float32), cv2.INTER_AREA, 
                     borderMode=cv2.BORDER_TRANSPARENT)

def create_mosaic(images, origins):
    """
    Stitches images together in order of distance from the origin.
    """

    central_index = 0
    for i in range(0, len(origins)):
        if origins[i] == (0, 0):
            central_index = i
            break
            
    central_image = images[central_index]
    central_origin = origins[central_index]
    
    zipped = list(zip(origins, images))
    func = lambda x: math.sqrt(x[0][0] ** 2 + x[0][1] ** 2)
    dist_sorted = sorted(zipped, key=func, reverse=True)
    x_sorted = sorted(zipped, key=lambda x: x[0][0])
    y_sorted = sorted(zipped, key=lambda x: x[0][1])
    
    if x_sorted[0][0][0] > 0: cent_x = 0
    else: cent_x = abs(x_sorted[0][0][0])
        
    if y_sorted[0][0][1] > 0: cent_y = 0
    else: cent_y = abs(y_sorted[0][0][1])
        
    spots = []
    for origin in origins:
        spots.append((origin[0]+cent_x, origin[1] + cent_y))
        
    zipped_spots = list(zip(spots, images))
    
    total_height, total_width = 0, 0
    for spot, image in zipped_spots:
        total_width = max(total_width, spot[0]+image.shape[1])
        total_height = max(total_height, spot[1]+image.shape[0])
        
    stitch = np.zeros((total_height, total_width, 4), np.uint8)
    
    for image in dist_sorted:
        offset_y = image[0][1] + cent_y
        offset_x = image[0][0] + cent_x
        end_y = offset_y + image[1].shape[0]
        end_x = offset_x + image[1].shape[1]
        
        stitch_cur = stitch[offset_y:end_y, offset_x:end_x, :4]
        condition = image[1][:, :, 3] > 0 if image[1].shape[-1] == 4 else image[1][:, :, 0] > -1
        stitch_cur[condition] = image[1][condition]
        
    return stitch

def create_panorama(images, center):
    """
    Combines the pipeline to create the final panorama image.
    """

    # Dynamically calculate focal length based on image resolution
    h, w = images[0].shape[:2]
    f = max(h, w) 
    H = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]])
    
    for i in range(len(images)):
        images[i] = cylindrical_warp_image(images[i], H)
        
    panorama = None
    
    for i in range(center):
        print(f'Stitching images {i+1}, {i+2} (Left side)')
        image_warped, image_origin = warp_image(images[i], compute_homography(images[i + 1], images[i]))
        panorama = create_mosaic([image_warped, images[i+1]], [image_origin, (0,0)])
        images[i + 1] = panorama
        
    for i in range(center, len(images)-1):
        print(f'Stitching images {i+1}, {i+2} (Right side)')
        image_warped, image_origin = warp_image(images[i+1], compute_homography(images[i], images[i + 1]))
        panorama = create_mosaic([images[i], image_warped], [(0,0), image_origin])
        images[i + 1] = panorama
        
    return panorama

if __name__ == '__main__':

    # Use glob to automatically grab all jpg/png files in your directory
    # Alternatively, specify them manually in a list.
    image_paths = sorted(glob.glob("images/*.*"))
    
    if not image_paths:
        print("No images found! Make sure you put them in an 'images' folder.")
    else:
        images = []
        for img_path in image_paths:
            img = cv2.imread(img_path)
            if img is not None:
                # Downscale the image to prevent excess RAM usage 
                h, w = img.shape[:2]
                max_dim = 800.0
                if max(h, w) > max_dim:
                    scale = max_dim / max(h, w)
                    img = cv2.resize(img, (int(w * scale), int(h * scale)))
                images.append(img)
                
        print(f"Loaded and resized {len(images)} images for mosaicing.")
        
        if len(images) > 1:
            center_index = len(images) // 2
            final_panorama = create_panorama(images, center_index)
            
            plt.figure(figsize=(20,10))
            plt.imshow(cv2.cvtColor(final_panorama, cv2.COLOR_BGRA2RGBA))
            plt.axis('off')
            plt.title('Final Panorama Image', size=20)
            plt.show()
            
            # Save the image to your hard drive
            cv2.imwrite("final_panorama.png", final_panorama)
            print("Saved final_panorama.png to your current directory.")