                #load image created by SRTE39 
                nadir_image_netcdf = outputDir_SRTE + 'Netcdf/' + file_name_prefix + '_FRP_pict00_{0:04d}_{1:02d}.nc'.format(int(time),int(100*(time-int(time))))
                ncfile = Dataset(nadir_image_netcdf,'r')
                ncx  = ncfile.variables['x']
                ncy  = ncfile.variables['y']
                ncT  = ncfile.variables['T_rad']
                #1D var
                xSRTE = ncx[:]
                ySRTE = ncy[:]
                #2D var
                Temp_SRTE39 = ncT[:,:]
                # close file
                ncfile.close()

                #plot MirCam, Vis, + simulated Nadir and (45,45) image + FRP time series; 
                #assume first image defined in campera spec is the nadir image
                ##################################
                mpl.rcParams['text.usetex'] = True
                mpl.rcParams['font.family'] = 'Comic Sans MS'
                mpl.rcParams['axes.linewidth'] = 1
                mpl.rcParams['axes.labelsize'] = 14.
                mpl.rcParams['xtick.labelsize'] = 12.
                mpl.rcParams['ytick.labelsize'] = 12.
                mpl.rcParams['figure.subplot.left'] = .11
                mpl.rcParams['figure.subplot.right'] = .98
                mpl.rcParams['figure.subplot.top'] = .86
                mpl.rcParams['figure.subplot.bottom'] = .1
                mpl.rcParams['figure.subplot.hspace'] = 0.1
                mpl.rcParams['figure.subplot.wspace'] = 0.1
                
                fig = plt.figure(figsize=(12, 7),dpi=120)
                gs = mpl.gridspec.GridSpec(1, 2)
                
                #plot input parameters 
                gs0 = mpl.gridspec.GridSpecFromSubplotSpec(4, 6,subplot_spec=gs[0])
                index = np.where(mean_std_val['ros'][0,:] !=0 )
                field_unit = [' (m/s)',' (kW/m)',' (K)',' (m/s)']
                for i_field, field in enumerate(['ros','FI','Temp','wind']):
                    ax = plt.subplot(gs0[i_field:i_field+1,:5])
                    if field == 'wind':
                        ax.plot   (mean_std_val[field][0,index].flatten(),mean_std_val[field][1,index].flatten(),color='black',marker='o',linestyle='-',label='wind speed')
                        bx = ax.twinx()
                        bx.plot(mean_std_val[field][0,index].flatten(),mean_std_val[field][2,index].flatten(),color='black',marker='>',linestyle='--',label='wind dir')
                        bx.set_ylabel('wind dir (degree)')
                        bx.set_ylim(150,310)
                    elif field == 'Temp':
                        ax.plot(mean_std_val[field][0,index].flatten(),mean_std_val[field][1,index].flatten(),color='black',marker='o',linestyle='-',label='fire front') 
                        ax.plot(mean_std_val[field][0,index].flatten(),mean_std_val[field][2,index].flatten(),color='black',marker='<',linestyle='--',label='all fuel') 
                    else:
                        ax.plot(mean_std_val[field][0,index].flatten(),mean_std_val[field][1,index].flatten(),color='black')
                        ax.errorbar(mean_std_val[field][0,index].flatten(),mean_std_val[field][1,index].flatten(), yerr=mean_std_val[field][2,index].flatten(), fmt='o',color='black')
                    if i_field != 3:
                        ax.set_xticklabels([])
                    ax.set_xlim(0,time_arr.max())
                    field_corr = field
                    if field == 'Temp':
                        field_corr = 'max T'
                        handles, labels = ax.get_legend_handles_labels()
                        leg = ax.legend(handles[::-1], labels[::-1],loc="upper right", shadow=False,prop={'size':10},fancybox=True,)
                        leg.get_frame().set_alpha(0.5)
                    elif field == 'wind':
                        field_corr = 'wind speed'
                        #legend wind speed
                        handles, labels = ax.get_legend_handles_labels()
                        leg = ax.legend(handles[::-1], labels[::-1],loc="upper left", shadow=False,prop={'size':10},fancybox=True,)
                        leg.get_frame().set_alpha(0.5)
                        
                        handles, labels = bx.get_legend_handles_labels()
                        leg = bx.legend(handles[::-1], labels[::-1],loc="upper right", shadow=False,prop={'size':10},fancybox=True,)
                        leg.get_frame().set_alpha(0.5)

                    ax.set_ylabel(field_corr+field_unit[i_field])

                    if field == 'ros':
                        ax.set_ylim(0.01,.11)
                    elif field == 'FI':
                        ax.set_ylim(400,2000)
                    elif field == 'Temp':
                        ax.set_ylim(300,1200)
                    elif field == 'wind':
                        ax.set_ylim(0.,3.)

                gs1 = mpl.gridspec.GridSpecFromSubplotSpec(5, 6,subplot_spec=gs[1])
                
                #nadir modelled image
                ax = plt.subplot(gs1[:2,:3])
                vmin = 300  # min([Temp_SRTE39.min(),firefront2D.Temp.min()])
                vmax = 1200 # max([Temp_SRTE39.max(),firefront2D.Temp.max()])
                #im1 = ax.imshow(Temp_SRTE39,origin='lower',extent=(xSRTE.min(),xSRTE.max(),ySRTE.min(),ySRTE.max()),\
                im1 = ax.imshow(Temp_SRTE39,origin='lower',\
                                interpolation='nearest',vmin=vmin,vmax=vmax)
                ax.set_axis_off()
                ax.text(10,10,'model MIR Nadir',color='white')
                print  'max modelled = ',Temp_SRTE39.max()


                #agema image
                ax = plt.subplot(gs1[2:4,:3])
                #find and load the frame
                index_MirNadirFrame = np.abs(filetimeMir_nadir-time).argmin()
                if (filetimeMir_nadir[index_MirNadirFrame]-time) >= .5:
                    print 'issue in selection of the raw mir image'
                    pdb.set_trace()
                image_filename = dir_postproc_MirNadirImage + filenamesMir_nadir[index_MirNadirFrame] + 'envi.img'
                mirCam_raw = enviFile_utils.load(image_filename)
                #apply filter
                index_bckgrd = np.where(mirCam_raw[:,:,0] < 476 )
                T_bckgrd = mirCam_raw.min()
                BT         = mirCam_raw[:,:,0].flatten()
                wavelength = 3.9 + np.zeros(BT.shape[0])
                radiance = planck_radiance(wavelength, BT)
                radiance = radiance / .3
                BT       = planck_temperature(wavelength, radiance)
                BT       = BT.reshape([320,240])
                BT[index_bckgrd] = T_bckgrd
                im2 = ax.imshow(BT.T,vmin=vmin,vmax=vmax,interpolation='nearest')
                ax.text(10,230,r'Camera MIR Nadir',color='white')
                ax.set_axis_off()
                print  'max raw        = ',BT.max()
                print  'max georef raw = ',firefront2D.Temp.max()

                # low resolution input image used in 3DfireScene
                ax = plt.subplot(gs1[:2,3:])
                ax.imshow(firefront2D.Temp.T[6:40,:],interpolation='nearest',origin='lower',vmin=vmin,vmax=vmax)
                ax.set_axis_off()
                ax.text(.5,1,r'Camera MIR Nadir low res.',color='white')
            
                '''
                #(45,45) modelled image
                ax = plt.subplot(gs1[:2,3:])
                ax.imshow(offnadir_image,interpolation='nearest',vmin=vmin,vmax=vmax)
                ax.set_axis_off()
                ax.text(10,230,r'model MIR: $\theta={0:2.0f}$'.format(theta_pc[1]*180/3.14)+r'$^{o}$, '+\
                                                    r'$\phi={0:2.0f}$'.format(phi_pc[1]*180/3.14)+r'$^{o}$, ',color='white')
                '''

                #visible image
                ax = plt.subplot(gs1[2:4,3:])
                index_time_2 = np.argmin(np.abs(legria_time - time ))
                visible_image = legria[index_time_2]
                diff_time_legria = legria_time[index_time_2] - time
                
                img = Image.open(visible_image)
                crop_l = 17     # this crop the 360x360 georef frame
                crop_u = 58
                crop_r = 337
                crop_b = 298
                ax.imshow(img.crop(box=(crop_l,crop_u,crop_r,crop_b)))
                ax.set_axis_off()

                #FRP time series
                ax = plt.subplot(gs1[4,:])
                ax.plot(time_frp[0],time_frp[1]*1.e3,'k-',label='measured FRP')
                index = np.where(time_frp_model[2,:] !=0 )
                #ax.scatter(time_frp_model[0][index],time_frp_model[1][index],color='k',            label=r'model mir nadir')
                ax.scatter(time_frp_model[0][index],time_frp_model[2][index],color='r', marker='o',label=r'modeled nadir FRP')
                #ax.scatter(time_frp_model[0][index],time_frp_model[3][index],color='r',            label=r'model mir $\theta={0:2.0f}$'.format(theta_pc[1]*180/3.14)+r'$^{o}$')
                #ax.scatter(time_frp_model[0][index],time_frp_model[4][index],color='r', marker='+',label=r'model true $\theta={0:2.0f}$'.format(theta_pc[1]*180/3.14)+r'$^{o}$')
                ax.plot(time_frp_lowRes[0],time_frp_lowRes[1],'k--',label='measured FRP low res')
                

                handles, labels = ax.get_legend_handles_labels()
                leg = ax.legend(handles[::-1], labels[::-1],loc="upper right", shadow=False,prop={'size':10},fancybox=True,)
                leg.get_frame().set_alpha(0.5)

                ax.set_xlabel('time (s)')
                ax.set_ylabel('FRP (kW)')
                ax.set_xlim(0,500)
                ax.set_ylim(0,1000)

                #im2 = ax.imshow(firefront2D.Temp.T,origin='lower',extent=extent_172,vmin=vmin,vmax=vmax,interpolation='nearest')
                #colorbar
                cbaxes = fig.add_axes([0.575, 0.92, 0.4, 0.03])
                cbar = plt.colorbar(im2,cax = cbaxes,orientation='horizontal')
                cbar.ax.set_xlabel('T(K)')
                #print time
                plt.text(-.85,.3,'t = {0:6.3f} s'.format(time))

                dir_name = outputDir + 'build_firescene_' + name_simu + '_{0:03d}'.format(int(round(time,0))) + '/'
                ensure_dir(dir_name)
                fig.savefig( dir_name + 'buid_comparison_{0:03d}s.png'.format(int(round(time,0))))
                plt.close(fig)


                #postprocessing
                ###############

                #plot histogram in the flaming and in the trail of the fire
                #create a mask for each zone
                mpl.rcParams['text.usetex'] = True
                mpl.rcParams['font.family'] = 'Comic Sans MS'
                mpl.rcParams['axes.linewidth'] = 1
                mpl.rcParams['axes.labelsize'] = 14.
                mpl.rcParams['xtick.labelsize'] = 12.
                mpl.rcParams['ytick.labelsize'] = 12.
                mpl.rcParams['figure.subplot.left'] = .1
                mpl.rcParams['figure.subplot.right'] = .95
                mpl.rcParams['figure.subplot.top'] = .86
                mpl.rcParams['figure.subplot.bottom'] = .1
                mpl.rcParams['figure.subplot.hspace'] = 0.15
                mpl.rcParams['figure.subplot.wspace'] = 0.18
                fig = plt.figure()
                
                #modelled image
                ax = plt.subplot(221)
                mask_ = np.ma.masked_where(mask_regime == 1, nadir_image_native_res)                
                ax.imshow(mask_.T[6:40,:],origin='lower',interpolation='nearest',vmin=vmin,vmax=vmax)
                mask_ = np.ma.masked_where(mask_regime != 1, nadir_image_native_res)
                ax.imshow(mask_.T[6:40,:],origin='lower',interpolation='nearest',vmin=vmin,vmax=vmax,alpha=0.3)
                ax.text(1.5,1,r'georef modelled MIR ',color='white')
                ax.tick_params(\
                    axis='x',          # changes apply to the x-axis
                    which='both',      # both major and minor ticks are affected
                    bottom='off',      # ticks along the bottom edge are off
                    top='off',         # ticks along the top edge are off
                    labelbottom='off') # labels along the bottom edge are off
                ax.tick_params(\
                    axis='y',          # changes apply to the x-axis
                    which='both',      # both major and minor ticks are affected
                    right='off',      # ticks along the bottom edge are off
                    left='off',         # ticks along the top edge are off
                    labelleft='off') # labels along the bottom edge are off

                #obs image
                ax = plt.subplot(222)
                mask_ = np.ma.masked_where(mask_regime == 1, firefront2D.Temp)
                ax.imshow(mask_.T[6:40,:],origin='lower',interpolation='nearest',vmin=vmin,vmax=vmax)
                mask_ = np.ma.masked_where(mask_regime != 1, firefront2D.Temp)
                ax.imshow(mask_.T[6:40,:],origin='lower',interpolation='nearest',vmin=vmin,vmax=vmax,alpha=.3)

                ax.text(1.5,1,r'georef obs MIR',color='white')
                ax.tick_params(\
                    axis='x',          # changes apply to the x-axis
                    which='both',      # both major and minor ticks are affected
                    bottom='off',      # ticks along the bottom edge are off
                    top='off',         # ticks along the top edge are off
                    labelbottom='off') # labels along the bottom edge are off
                ax.tick_params(\
                    axis='y',          # changes apply to the x-axis
                    which='both',      # both major and minor ticks are affected
                    right='off',      # ticks along the bottom edge are off
                    left='off',         # ticks along the top edge are off
                    labelleft='off') # labels along the bottom edge are off

                #color bar
                cbaxes = fig.add_axes([0.15, 0.92, 0.7, 0.03])
                cbar = plt.colorbar(im2,cax = cbaxes,orientation='horizontal')
                plt.text(1.05,0.1,'T(K)')

                #print time
                plt.text(-.185,0.1,'t = {0:6.3f} s'.format(time))

                #hist for flaming
                ax = plt.subplot(223)
                index_flame = np.where( mask_regime == 2)
                hist_mm,bin_edges_mm = np.histogram(nadir_image_native_res[index_flame],range=(300,1200))
                hist_me,bin_edges_me = np.histogram(firefront2D.Temp[index_flame],range=(300,1200))
                
                width_bar_mm = bin_edges_mm[1:]-bin_edges_mm[:-1]
                ax.bar(bin_edges_mm[:-1],hist_mm,color='blue',width=width_bar_mm,label='model')
                width_bar_me = bin_edges_me[1:]-bin_edges_me[:-1]
                ax.bar(bin_edges_me[:-1],hist_me,color='green',width=width_bar_me,alpha=0.5,label='obs')
                handles, labels = ax.get_legend_handles_labels()
                leg = ax.legend(handles[::-1], labels[::-1],loc="upper right", shadow=False,prop={'size':10},fancybox=True,)
                leg.get_frame().set_alpha(0.5)

                ax.set_title('flaming')
                ax.set_ylabel('nbre cells')
                ax.set_xlabel('T(K)')
                ax.set_xlim(300,1200)

                #hist for cooling trail                
                ax = plt.subplot(224)
                index_trail = np.where( mask_regime == 1)
                hist_mm,bin_edges_mm = np.histogram(nadir_image_native_res[index_trail],range=(300,1200))
                hist_me,bin_edges_me = np.histogram(firefront2D.Temp[index_trail],range=(300,1200))
                
                width_bar_mm = bin_edges_mm[1:]-bin_edges_mm[:-1]
                ax.bar(bin_edges_mm[:-1],hist_mm,color='blue',width=width_bar_mm)
                width_bar_me = bin_edges_me[1:]-bin_edges_me[:-1]
                ax.bar(bin_edges_me[:-1],hist_me,color='green',width=width_bar_me,alpha=0.5)

                ax.set_title('cooling trail')
                ax.set_xlabel('T(K)')
                ax.set_xlim(300,1200)

                dir_name = outputDir + 'build_firescene_' + name_simu + '_{0:03d}'.format(int(round(time,0))) + '/'
                fig.savefig(dir_name + 'histgram_mod_obs_{0:03d}s.png'.format(int(round(time,0))))
                plt.close(fig)
