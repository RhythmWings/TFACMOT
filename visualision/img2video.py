import cv2

def main():    
    data_path = r"result/VirConvTrack/0001/2D/" 
    fps = 10          
    size = (1242, 375) # 18,19:(1238, 374) || 0,1,8,10:(1242, 375)
    video = cv2.VideoWriter(
        "VirConvTrack_0001_181-441.mp4",
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        size
    )
    
    for i in range(181,441): #18:337 || 10:292 || 8:388 || 19:1057 || 0:152 || 1:176, 181-441
        image_path = data_path + "%d.png" %i
        #print(image_path)
        img = cv2.imread(image_path)
        video.write(img)
    
    video.release()
    cv2.destroyAllWindows()
    
if __name__ == "__main__":
    main()
