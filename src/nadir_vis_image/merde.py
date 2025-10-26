            '''
            #get plume mask on coarser resolution
            nx_new = img1_geo_previous.shape[0]/10; ny_new = img1_geo_previous.shape[1]/10
            img1_geo_previous_gray_low_res = cv2.resize(cv2.cvtColor(img1_geo_previous, cv2.COLOR_BGR2GRAY), (nx_new,ny_new))
            img_backgrd_gray_low_res       = cv2.resize(img_backgrd_gray,  (nx_new,ny_new))
            idx = np.where(   ((np.array(img1_geo_previous_gray_low_res,dtype=np.float)-np.array(img_backgrd_gray_low_res,dtype=np.float)) > 10 ) \
                             & (img1_geo_previous_gray_low_res>0)                                                                          \
                             & (img_backgrd_gray_low_res>0)                                                                                )
            mask = np.zeros([img1_geo_previous_gray_low_res.shape[0],img1_geo_previous_gray_low_res.shape[1]])
            mask[idx] = 1
            
            #consider the plume only if cluster is large
            s = [[0,1,0], \
                 [1,1,1], \
                 [0,1,0]] # for diagonal
            label, num_cluster = ndimage.label(mask, structure=s )
            fraction_cluster = np.zeros(num_cluster)
            for i_cluster in range(num_cluster):
                idx = np.where(label == i_cluster+1)
                fraction_cluster[i_cluster] = 1.*len(idx[0])/(mask.shape[0]*mask.shape[1])
            if  fraction_cluster.max() > .03 : # we consider the plume 
                mask_plume = np.zeros_like(mask)
                idx_plume = np.where(label==fraction_cluster.argmax()+1)
                mask_plume[idx_plume]=1
                
                #fill gap by iverting the clustering
                mask_gap = np.zeros_like(mask_plume)
                idx = np.where(mask_plume==0)
                mask_gap[idx]=1
                label_gap, num_gap = ndimage.label(mask_gap, structure=s )
                for i_gap in range(num_gap):
                    idx = np.where(label_gap == i_gap+1)
                    if 1.*len(idx[0])>.5*(mask_gap.shape[0]*mask_gap.shape[1]):
                        continue
                    else:
                        mask_plume[idx] = 1

                mask_plume_geo = cv2.resize(mask_plume,img1_geo_previous.shape[:2],interpolation=0)
                #mm = cv2.cvtColor(img1_geo_previous, cv2.COLOR_BGR2GRAY)
                #plt.imshow(np.ma.masked_where(mask_plume==1,mm))
                #plt.show()

                #inverse mask_plume_geo in raw image frame 
                mask_plume = cv2.warpPerspective(mask_plume_geo.T,    np.linalg.inv(M_previous), (img1.shape[1],img1.shape[0]),borderValue=0,flags=cv2.INTER_NEAREST)

            else:
                mask_plume = None
                mask_plume_geo = None
            '''




        print ' | {:>7.1} | {:>4.2} | {:>5.2} | {:>4.2} |  {:>4.2} | '.format('', '', '', '', ''),
        print '{:>3d} | {:>3} || {:>5.2f} | {:>5.2f} '.format(i_backward, '' , last_max_corr, last_max_corr_cov),
        
        if M_last[0][0] == -999.:
            print '  no homography                    ', 
        if M_last[0][0] == -888.:
            print '  not enough point                  ', 

        if (i_backward > i_backward_limit) & (i_backward > -1*len(imgs_filename_ref_arr)):
            i_backward -= 1
            #img1_filename_id_previous_ = imgs_filename_id[idx_[i-2-i_backward]]
            img_ref, img_ir_ref, img_ref_filename = load_img_ref(imgs_filename_ref_arr[i_backward],img_backgrd,flag_ir,suffix_image_name,M_corReg_ir_vis,outDir,calibration_matrix=calibration_matrix)
            print '\r',

        else:
            np.save(outDir+'Homo_im2im_{:06d}'.format(img1_filename_id),[M_last,None,None,None, None, last_max_corr, last_max_corr_cov, img_ref_filename_possible_next])
            
            i_backward = -1
            img1_filename_id_previous_ = imgs_filename_ref_arr[i_backward]
            img_ref, img_ir_ref, img_ref_filename = load_img_ref(imgs_filename_ref_arr[i_backward],img_backgrd,flag_ir,suffix_image_name,\
                                                                 M_corReg_ir_vis,outDir,calibration_matrix=calibration_matrix)

            i += 1
            last_max_corr     = -999
            last_max_corr_cov = -999
            nbre_missed_frame += 1
            if nbre_missed_frame > nbre_missed_frame_limit:
                sys.exit()
            print ''

        continue    

GOPR7917.JPG GOPR7916.JPG   447  |   387.9 | 0.83 |  0.94 | 0.60 | 0.00 |  -1 |   0 ||  0.94 |  0.60    ok       0     1
GOPR7918.JPG GOPR7917.JPG   440  |   425.4 | 0.83 |  0.94 | 0.59 | 0.00 |  -1 |   0 ||  0.94 |  0.59    ok       0     1
GOPR7919.JPG GOPR7918.JPG   444  |   454.6 | 0.81 |  0.93 | 0.57 | 0.00 |  -1 |   0 ||  0.93 |  0.57    ok       0     1
GOPR7920.JPG GOPR7919.JPG   444  |   490.0 | 0.80 |  0.93 | 0.55 | 0.00 |  -1 |   1 ||  0.93 |  0.55    ok       0     1
GOPR7921.JPG GOPR7920.JPG   472  |   532.0 | 0.80 |  0.92 | 0.58 | 0.00 |  -1 |   0 ||  0.92 |  0.58    ok       0     1
GOPR7922.JPG GOPR7921.JPG   428  |   392.7 | 0.83 |  0.94 | 0.58 | 0.00 |  -1 |   0 ||  0.94 |  0.58    ok       0     1
GOPR7923.JPG GOPR7922.JPG   413  |   445.9 | 0.81 |  0.94 | 0.60 | 0.00 |  -1 |   0 ||  0.94 |  0.60    ok       0     1
GOPR7924.JPG GOPR7923.JPG   403  |   371.6 | 0.84 |  0.95 | 0.52 | 0.00 |  -1 |   1 ||  0.95 |  0.52    ok       0     1

GOPR7925.JPG GOPR7924.JPG   394  |   416.9 | 0.85 |  0.94 | 0.51 | 0.00 |  -1 |   0 ||  0.94 |  0.51    ok       0     1
GOPR7925.JPG GOPR7923.JPG   367  |   508.2 | 0.82 |  0.93 | 0.47 | 0.00 |  -1 |   0 ||  0.93 |  0.47    ok       0     2

GOPR7926.JPG GOPR7925.JPG   400  |   449.4 | 0.84 |  0.93 | 0.52 | 0.00 |  -1 |   0 ||  0.93 |  0.52    ok       0     1
GOPR7927.JPG GOPR7926.JPG   423  |   414.5 | 0.85 |  0.94 | 0.56 | 0.00 |  -1 |   0 ||  0.94 |  0.56    ok       0     1
