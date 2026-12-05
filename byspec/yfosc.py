import os
import re
import datetime
import dateutil.parser

import numpy as np
import scipy.signal as sg
import scipy.interpolate as intp
import scipy.optimize as opt
from scipy.ndimage.filters import median_filter
from astropy.table import Table
import astropy.io.fits as fits

import matplotlib.pyplot as plt
import matplotlib.ticker as tck
#from mpl_toolkits import mplot3d

from .utils import get_file
from .imageproc import combine_images, savgol_filter_2d
from .imageproc import combine_images
from .onedarray import (iterative_savgol_filter, get_simple_ccf,
                        gaussian, gengaussian,
                        find_shift_ccf,
                        get_local_minima)
from .common import (FOSCReducer, find_distortion,
                     find_longslit_wavelength,
                     find_echelle_wavelength,
                     get_echelle_spectype)

def print_wrapper(string, item):
    """A wrapper for obslog printing

    """
    datatype = item['datatype']
    objname  = item['object']

    if datatype=='BIAS':
        # bias, use dim (2)
        return '\033[2m'+string.replace('\033[0m', '')+'\033[0m'

    elif datatype in ['EXPOSE']:
        # science targets, use nighlights (1)
        return '\033[1m'+string.replace('\033[0m', '')+'\033[0m'

    elif datatype in ['LAMPFLAT', 'LAMP']:
        # lamp, use light yellow (93)
        return '\033[93m'+string.replace('\033[0m', '')+'\033[0m'

    else:
        return string

def make_obslog(path, display=True):
    obstable = Table(dtype=[
            ('frameid',     int),
            ('fileid',      str),
            ('datatype',    str),
            ('object',      str),
            ('exptime',     float),
            ('dateobs',     str),
            ('RAJ2000',     str),
            ('DEJ2000',     str),
            ('mode',        str),
            ('config',      str),
            ('slit',        str),
            #('filter',      str),
            ('binning',     str),
            ('gain',        float),
            ('rdspeed',     str),
            ('q99',         int),
            #('observer',    str),
        ], masked=True)

    fmt_str = ('  - {:7s} {:17s} {:>12s} {:>16s} {:>8} {:23s}'
               ' {:8s} {:8s} {:8s} {:7s} {:5s} {:7s} {:5s}')
    head_str = fmt_str.format('frameid', 'fileid', 'datatype', 'object',
                    'exptime', 'dateobs', 'mode', 'config',
                    'slit', 'binning', 'gain', 'rdspeed', 'q99')
    if display:
        print(head_str)

    fn_pattern = 'ljg2m401\-yf01\-(\d{8}\-\d{4}\-[a-z]\d{2})\.fits'

    for fname in sorted(os.listdir(path)):
        if not (fname.endswith('.fits') or fname.endswith('.fits.fz')):
            continue
        filename = os.path.join(path, fname)
        hdulst = fits.open(filename)
        if len(hdulst)==1:
            head = hdulst[0].header
            data = hdulst[0].data
        elif len(hdulst)==2:
            head = hdulst[1].header
            data = hdulst[1].data
        hdulst.close()

        # get fileid
        mobj = re.match(fn_pattern, fname)
        if not mobj:
            continue
        fileid      = mobj.group(1)

        # get header keywords
        frameid  = head['FRAMENUM']
        datatype = head['OBSTYPE']
        if datatype in ['BIAS', 'LAMPFLAT', 'LAMP']:
            ra, dec = '', ''
        else:
            ra  = head['RA']
            dec = head['DEC']
        objname = head['OBJECT']
        exptime = head['EXPTIME']
        dateobs = head['DATE-OBS']
        filter1 = head['FILTER1']
        filter2 = head['FILTER2']
        filter3 = head['FILTER3']
        filter4 = head['FILTER4']
        filter5 = head['FILTER5']
        filter6 = head['FILTER6']
        filter7 = head['FILTER7']

        #print(frameid, fileid, datatype, exptime, dateobs, filter1, filter2,
        #  filter3, filter4, filter5, filter6, filter7)

        # determine instrument mode and config
        if datatype=='BIAS' and exptime < 0.1:
            # BIAS is shared for all modes and configs
            objname = 'BIAS'
            mode, config, slit = '', '', ''
        elif filter1[0:5]=='lslit' and filter3[0:7]!='echelle':
            mode = 'longslit'
            config = filter3
            slit = filter1[5:].replace('_', '.') + '"'
        elif filter1[0:5]=='sslit' and filter3[0:7]=='echelle':
            mode = 'echelle'
            config = filter3
            slit = filter1[5:].replace('_', '.') + '"'
        else:
            mode = 'unknown'
            config = filter3
            slit = 'unknown'

        # determine the datatype and objname if this frame is not BIAS
        if datatype != 'BIAS' and filter6=='mirror_in':
            if datatype=='LAMPFLAT' and filter7=='lamp_halogen':
                objname = 'FLAT'
            elif datatype=='EXPOSE':
                if filter7=='lamp_neon_helium':
                    datatype = 'LAMP'
                    objname = 'HeNe'
                elif filter7=='lamp_fe_argon':
                    datatype = 'LAMP'
                    objname = 'FeAr'
                else:
                    objname = 'unknown'
            else:
                pass


        # determine CCD parameters (binning, gain, readout noise)
        ccdsum = head['CCDSUM']
        binning = ccdsum.replace(' ','x')
        gain    = head['GAIN']
        rdspeed = str(int(head['RDSPEED']))+'kps'
        rdnoise = head['RDNOISE']

        # get 99 percentile
        q99 = np.percentile(data, 99)
    
        obstable.add_row((frameid, fileid, datatype, objname, exptime, dateobs,
                          ra, dec, mode, config, slit, binning, gain, rdspeed,
                          q99))

        if display:
            logitem = obstable[-1]

            string = fmt_str.format(
                    '[{:d}]'.format(frameid), str(fileid),
                    datatype,
                    objname,
                    '{:8.3f}'.format(exptime),
                    dateobs[0:23], mode, config, 
                    slit, binning, str(gain), rdspeed,
                    '{:5d}'.format(int(q99)),
                    )
            print(print_wrapper(string, logitem))

    obstable['exptime'].info.format='%7.3f'
    return obstable

def trim_rawdata(data):
    """Trim image"""
    ny, nx = data.shape
    if (ny, nx)==(4612, 2148):
        #y1, y2 = 1900, 4300
        y1, y2 = 1650, 4250
        # rows after trim: y2 - y1 = 2600
        return data[y1:y2, :]
    else:
        y1, y2 = 1650, 4250
        return data[y1:y2, :]
        #raise ValueError

def trim_longslit(data):
    """Trim"""
    ny, nx = data.shape
    if nx == 2048 and ny==2600:
        y1 = 500
        return data[y1:, :]
    else:
        print(data.shape)
        raise ValueError

def correct_overscan(data):
    ny, nx = data.shape
    if nx == 2148:
        overscan1 = data[:, 0:48] # first 50 columns are overscan regions
        overscan2 = data[:, -48:] # last 50 columns are overscan regions
        # take the mean of two prescan and overscan regions
        overdata = (overscan1.mean(axis=1) + overscan2.mean(axis=1))/2
        n = overdata.size
        ally = np.arange(ny)
        coeff = np.polyfit(ally, overdata, deg=1)
        overmean = np.polyval(coeff, ally)

        scidata = data[:, 50:-50]
        ncol = scidata.shape[1]
        overdata = np.repeat(overmean, ncol).reshape(-1, ncol)
        return scidata - overdata
    else:
        raise ValueError

def find_echelle_apertures(data, align_deg, scan_step):
    data = data.T
    ny, nx = data.shape
    allx = np.arange(nx)
    ally = np.arange(ny)

    logdata = np.log10(np.maximum(data, 1))

    x0 = nx//2
    x_lst = {-1:[], 1:[]}
    x1 = x0
    direction = -1
    icol = 0

    csec_i1 = -ny//2
    csec_i2 = ny + ny//2
    csec_lst  = np.zeros(csec_i2 - csec_i1)
    csec_nlst = np.zeros(csec_i2 - csec_i1, dtype=np.int32)

    param_lst = {-1:[], 1:[]}
    nodes_lst = {}

    def forward(x, p):
        deg = len(p) - 1 # determine the polynomial degree
        res = p[0]
        for i in range(deg):
            res = res*x + p[i+1]
        return res
    def forward_der(x, p):
        deg = len(p)-1  # determine the polynomial degree
        p_der = [(deg-i)*p[i] for i in range(deg)]
        return forward(x, p_der)
    def backward(y, p):
        x = y
        for ite in range(20):
            dy    = forward(x, p) - y
            y_der = forward_der(x, p)
            dx = dy/y_der
            x = x - dx
            if (abs(dx) < 1e-7).all():
                break
        return x
    def fitfunc(p, interfunc, n):
        return interfunc(forward(np.arange(n), p[0:-1])) + p[-1]
    def resfunc(p, interfunc, flux0, mask=None):
        res_lst = flux0 - fitfunc(p, interfunc, flux0.size)
        if mask is None:
            mask = np.ones_like(flux0, dtype=bool)
        return res_lst[mask]
    def find_shift(flux0, flux1, deg):
        #p0 = [1.0, 0.0, 0.0]
        #p0 = [0.0, 1.0, 0.0, 0.0]
        #p0 = [0.0, 0.0, 1.0, 0.0, 0.0]

        p0 = [0.0 for i in range(deg+1)]
        p0[-3] = 1.0

        interfunc = intp.InterpolatedUnivariateSpline(
                    np.arange(flux1.size), flux1, k=3, ext=3)
        mask = np.ones_like(flux0, dtype=bool)
        clipping = 5.
        for i in range(10):
            p, _ = opt.leastsq(resfunc, p0, args=(interfunc, flux0, mask))
            res_lst = resfunc(p, interfunc, flux0)
            std  = res_lst.std()
            mask1 = res_lst <  clipping*std
            mask2 = res_lst > -clipping*std
            new_mask = mask1*mask2
            if new_mask.sum() == mask.sum():
                break
            mask = new_mask
        return p, mask

    while(True):
        nodes_lst[x1] = []

        flux1 = logdata[:,x1]
        linflux1 = np.median(data[:,x1-2:x1+3], axis=1)

        if icol == 0:
            flux1_center = flux1

            # the middle column
            i1 = 0 - csec_i1
            i2 = ny - csec_i1
            # stack the linear flux to the stacked cross-section
            csec_lst[i1:i2] += linflux1
            csec_nlst[i1:i2] += 1

        else:
            param, _ = find_shift(flux0, flux1, deg=align_deg)
            param_lst[direction].append(param[0:-1])
            ysta, yend = 0., ny-1.
            for param in param_lst[direction][::-1]:
                ysta = backward(ysta, param)
                yend = backward(yend, param)
            # interpolate the new crosssection
            ynew = np.linspace(ysta, yend, ny)
            interfunc = intp.InterpolatedUnivariateSpline(ynew, linflux1, k=3)
            #
            ysta_int = int(round(ysta))
            yend_int = int(round(yend))
            fnew = interfunc(np.arange(ysta_int, yend_int+1))
            i1 = ysta_int - csec_i1
            i2 = yend_int + 1 - csec_i1
            csec_lst[i1:i2] += fnew
            csec_nlst[i1:i2] += 1

        x1 += direction*scan_step
        if x1 <= 10:
            direction = +1
            x1 = x0 + direction*scan_step
            x_lst[direction].append(x1)
            flux0 = flux1_center
            icol += 1
            continue
        elif x1 >= nx - 10:
            # scan ends
            break
        else:
            x_lst[direction].append(x1)
            flux0 = flux1
            icol += 1
            continue
    #
    i_nonzero = np.nonzero(csec_nlst)[0]
    istart, iend = i_nonzero[0], i_nonzero[-1]
    csec_ylst = np.arange(csec_lst.size) + csec_i1

    x = csec_ylst[istart:iend]
    y = csec_lst[istart:iend]
    x = x[100:-30]
    y = y[100:-30]
    n = y.size

    #########################
    ## cross-section stacking
    #fig = plt.figure()
    #ax1 = fig.add_subplot(211)
    #ax2 = fig.add_subplot(212)
    #for x0 in np.arange(nx//2, nx, 100):
    #    ax1.plot(data[:,x0], lw=0.5)
    #ax1.set_yscale('log')
    #ax2.plot(x, y, lw=0.5)
    #ax2.set_yscale('log')
    #plt.show()

    ############################

    winmask = np.zeros_like(y, dtype=bool)
    xnodes = [100, 1100]
    wnodes = [30, 240]
    snodes = [20, 220]
    c1 = np.polyfit(xnodes, wnodes, deg=len(xnodes)-1)
    c2 = np.polyfit(xnodes, snodes, deg=len(xnodes)-1) 
    get_winlen = lambda x: np.polyval(c1, x)
    get_gaplen = lambda x: np.polyval(c2, x)
    for i1 in np.arange(0, n):
        winlen = get_winlen(i1)
        gaplen = get_gaplen(i1)
        gaplen = max(gaplen, 5)
        percent = gaplen/winlen*100
        i2 = i1 + int(winlen)
        if i2 >= n-1:
            break
        v = np.percentile(y[i1:i2], percent)
        pick = y[i1:i2]>v
        if (~pick).sum()==0:
            pick[pick.argmin()] = False
        idx = np.nonzero(pick)[0]
        winmask[idx+i1] = True

    bkgmask = ~winmask
    maxiter = 10
    for ite in range(maxiter):
        c = np.polyfit(x[bkgmask], np.log(y[bkgmask]), deg=15)
        newy = np.polyval(c, x)
        resy = np.log(y) - newy
        std = resy[bkgmask].std()
        newbkgmask = resy < 2*std
        if newbkgmask.sum() == bkgmask.sum():
            break
        bkgmask = newbkgmask

    aper_mask = y > np.exp(newy + 3*std)
    aper_idx = np.nonzero(aper_mask)[0]

    gap_mask = ~aper_mask
    gap_idx = np.nonzero(gap_mask)[0]

    max_order_width = 120
    min_order_width = 3

    order_index_lst = []
    for group in np.split(aper_idx, np.where(np.diff(aper_idx)>3)[0]+1):
        i1 = group[0]
        i2 = group[-1]
        if i2-i1 > max_order_width or i2-i1<min_order_width:
            continue
        chunk = y[i1:i2]
        m = chunk > (chunk.max()*0.3 + chunk.min()*0.7)
        i11 = np.nonzero(m)[0][0] + i1
        i22 = np.nonzero(m)[0][-1] + i1
        order_index_lst.append((i11, i22))

    norder = len(order_index_lst)
    order_lst = np.arange(norder)
    order_cen_lst = np.array([(i1+i2)/2 for i1, i2 in order_index_lst])
    goodmask = np.zeros(norder, dtype=bool)
    goodmask[0:10] = True

    ### find good orders
    #fig3 = plt.figure()
    #ax31 = fig3.add_subplot(211)
    #ax32 = fig3.add_subplot(212)
    #ax31.plot(order_lst[goodmask], order_cen_lst[goodmask], 'o', c='C0')
    #ax31.plot(order_lst[~goodmask], order_cen_lst[~goodmask], 'o', c='none', mec='C0')
    for i in range((~goodmask).sum()):
        fintp = intp.InterpolatedUnivariateSpline(
                np.arange(goodmask.sum()), order_cen_lst[goodmask], k=3)
        newcen = fintp(goodmask.sum())
        #ax31.axhline(newcen, color='k', ls='--')
        min_order = None
        min_dist = 9999
        for iorder, cen in enumerate(order_cen_lst):
            if abs(cen - newcen) < min_dist:
                min_dist = abs(cen - newcen)
                min_order = iorder
        goodmask[min_order] = True
        if newcen > order_cen_lst[-1]:
            break
    #ax31.plot(order_lst[goodmask], order_cen_lst[goodmask], 'o', c='C0', ms=2)

    # plot co-added cross-order profiles
    fig2 = plt.figure(dpi=200, figsize=(6, 3.7))
    ax2 = fig2.add_axes([0.12, 0.13, 0.85, 0.83])
    ax2.plot(x, y, lw=0.8)
    #ax2.plot(x[aper_idx], y[aper_idx], 'o', ms=1)
    ax2.plot(x, np.exp(newy), '-')
    ax2.set_yscale('log')
    _y1, _y2 = ax2.get_ylim()
    for iorder, (i1, i2) in enumerate(order_index_lst):
        if goodmask[iorder]:
            color = 'C0'
        else:
            color = 'C1'
        ax2.fill_betweenx([_y1, _y2], x[i1], x[i2], color=color, alpha=0.2, lw=0)
    ax2.plot(x, np.exp(newy+3*std), '--')
    ax2.set_ylim(_y1,_y2)
    ax2.set_xlabel('Y (pixel)')
    ax2.set_ylabel('Flux')

    # plot all detected orders
    fig = plt.figure(dpi=200, figsize=(6, 3.7))
    ax = fig.add_axes([0.12, 0.13, 0.85, 0.83])
    ax.imshow(np.log10(data), cmap='gray')

    coeff_lst = []
    for iorder, (i1, i2) in enumerate(order_index_lst):
        cen = (x[i1] + x[i2])/2
        xnode_lst = [x0]
        ynode_lst = [cen]
        for direction in [-1, 1]:
            cen1 = cen
            for icol, param in enumerate(param_lst[direction]):
                cen1 = forward(cen1, param)
                xcol = x_lst[direction][icol]
                xnode_lst.append(xcol)
                ynode_lst.append(cen1)
        xnode_lst = np.array(xnode_lst)
        ynode_lst = np.array(ynode_lst)
        # resort
        args = xnode_lst.argsort()
        xnode_lst = xnode_lst[args]
        ynode_lst = ynode_lst[args]
        # fit polynomial with 3rd degree
        c = np.polyfit(xnode_lst, ynode_lst, deg=3)
        coeff_lst.append(c)

        if goodmask[iorder]:
            color = 'C0'
            ls = '-'
        else:
            color = 'C1'
            ls = '--'
        # plot node
        ax.plot(xnode_lst, ynode_lst, 'o', c=color, lw=0.5, ms=2, mew=0)
        # plot positions
        ax.plot(allx, np.polyval(c, allx), ls=ls, c=color, lw=0.5)

        #fig0 = plt.figure()
        #ax01 = fig0.add_subplot(211)
        #ax02 = fig0.add_subplot(212)
        #ax01.plot(xnode_lst, ynode_lst, 'o', ms=3)
        #ax01.plot(allx, np.polyval(c, allx), '-')
        #ax02.plot(xnode_lst, ynode_lst - np.polyval(c, xnode_lst), 'o', ms=3)
        #fig0.savefig('order_{}.png'.format(iorder))
        #plt.close(fig0)
        
    ax.set_xlim(0, nx-1)
    ax.set_ylim(0, ny-1)
    ax.set_xlabel('X (pixel)')
    ax.set_ylabel('Y (pixel)')

    return coeff_lst, goodmask, fig, fig2

def get_longslit_sensmap(data):
    ny, nx = data.shape
    allx = np.arange(nx)
    ally = np.arange(ny)
    sensmap = np.ones_like(data, dtype=np.float64)

    for x in allx:
        # take columns
        flux1d = data[:, x]
        flux1d_sm, _, mask, std = iterative_savgol_filter(
                                    flux1d,
                                    winlen=51, order=3, mode='interp',
                                    upper_clip=6, lower_clip=6, maxiter=10)
        sensmap[:, x] = flux1d/flux1d_sm

    return sensmap

def select_calib_from_database(index_file, lamp, mode, config, dateobs):
    calibtable = Table.read(index_file, format='ascii.fixed_width_two_line')

    # select the corresponding arclamp, mode, and config
    mask = (calibtable['object'] == lamp) * \
           (calibtable['mode']   == mode) * \
           (calibtable['config'] == config)

    calibtable = calibtable[mask]
    
    input_date = dateutil.parser.parse(dateobs)

    # select the closest ThAr
    timediff = [(dateutil.parser.parse(t)-input_date).total_seconds()
                for t in calibtable['dateobs']]
    irow = np.abs(timediff).argmin()
    row = calibtable[irow]
    fileid = row['fileid']  # selected fileid
    md5    = row['md5']

    message = 'Select {} from database index as {} reference'.format(fileid, lamp)
    print(message)

    filepath = os.path.join('calib/yfosc/', 'wlcalib_{}.fits'.format(fileid))
    filename = get_file(filepath, md5)

    # load spec, calib, and aperset from selected FITS file
    hdu_lst = fits.open(filename)
    head = hdu_lst[0].header
    spec = hdu_lst[1].data
    linelist = Table(hdu_lst[2].data)
    hdu_lst.close()

    return spec, linelist


class YFOSC(FOSCReducer):
    def __init__(self, **kwargs):
        super(YFOSC, self).__init__(**kwargs)

    def make_obslog(self, filename=None):
        logtable = make_obslog(self.rawdata_path)

        # find obsdate
        self.obsdate = logtable[0]['dateobs'][0:10]

        if filename is None:
            filename = 'YFOSC.{}.txt'.format(self.obsdate)

        filename = os.path.join(self.reduction_path, filename)

        logtable.write(filename, format='ascii.fixed_width_two_line',
                       overwrite=True)

        self.logtable = logtable


    def get_bias(self):

        self.get_all_ccdconf()
        self.bias = {}

        for ccdconf in self.ccdconf_lst:
            ccdconf_string = self.get_ccdconf_string(ccdconf)
            bias_file = 'bias_{}.fits'.format(ccdconf_string)
            bias_filename = os.path.join(self.reduction_path, bias_file)
            if os.path.exists(bias_filename):
                hdulst = fits.open(bias_filename)
                bias_data = hdulst[1].data
                bias_img  = hdulst[2].data
                hdulst.close()
            else:
                print('Combine Bias')
                selectfunc = lambda item: item['datatype']=='BIAS' and \
                                self.get_ccdconf(item)==ccdconf

                item_lst = list(filter(selectfunc, self.logtable))
                if len(item_lst)==0:
                    continue

                data_lst = []
                for logitem in item_lst:
                    print(logitem['fileid'], logitem['datatype'])
                    filename = self.fileid_to_filename(logitem['fileid'])
                    data = fits.getdata(filename)
                    #data = trim_rawdata(data)
                    data = correct_overscan(data)
                    data_lst.append(data)
                data_lst = np.array(data_lst)

                bias_data = combine_images(data_lst, mode='mean',
                                upper_clip=5, maxiter=10, maskmode='max')

                # get the mean cross-section of coadded bias image
                section = bias_data.mean(axis=0)

                # fix the hot columns
                if section.size == 2048:
                    mask = np.ones(section.size, dtype=bool)
                    mask[1664:1668] = False
                    allx = np.arange(section.size)
                    fintp = intp.InterpolatedUnivariateSpline(
                            allx[mask], section[mask], k=3)
                    section = fintp(allx)

                # get the smoothed cross-section
                smsection = sg.savgol_filter(section,
                            window_length=151, polyorder=3)
                # broadcast the smoothed section to the entire image
                ny, nx = bias_data.shape
                #bias_img = np.repeat(smsection, nx).reshape(-1, nx)
                bias_img = np.tile(smsection, ny).reshape(ny, -1)

                # save to fits file
                hdulst = fits.HDUList([fits.PrimaryHDU(),
                                       fits.ImageHDU(data=bias_data),
                                       fits.ImageHDU(data=bias_img),
                                       ])
                hdulst.writeto(bias_filename, overwrite=True)

            self.bias[ccdconf] = bias_img

    def combine_flat(self):

        self.get_all_conf()
        self.flat = {}

        for conf in self.conf_lst:
            conf_string = self.get_conf_string(conf)
            flat_file = 'flat_{}.fits'.format(conf_string)
            flat_filename = os.path.join(self.reduction_path, flat_file)
            if os.path.exists(flat_filename):
                flat_data = fits.getdata(flat_filename)
            else:
                selectfunc = lambda item: item['datatype']=='LAMPFLAT' and \
                                self.get_conf(item)==conf

                item_lst = list(filter(selectfunc, self.logtable))

                if len(item_lst)==0:
                    continue

                print('Combine Flat for {}'.format(conf_string))

                data_lst = []
                for logitem in item_lst:
                    filename = self.fileid_to_filename(logitem['fileid'])
                    data = fits.getdata(filename)
                    data = correct_overscan(data)
                    ccdconf = self.get_ccdconf(logitem)
                    data = data - self.bias[ccdconf]

                    data = trim_rawdata(data)
                    data_lst.append(data)
                data_lst = np.array(data_lst)
                
                flat_data = combine_images(data_lst, mode='mean',
                                    upper_clip=5, maxiter=10, maskmode='max')
                fits.writeto(flat_filename, flat_data, overwrite=True)

            self.flat[conf] = flat_data

    def get_longslit_sens(self):
        self.sensmap = {}
        for conf, flat_data in self.flat.items():
            mode = conf[0]
            conf_string = self.get_conf_string(conf)
            if mode == 'longslit':
                sensmap = get_longslit_sensmap(flat_data)
                sens_file = 'sens_{}.fits'.format(conf_string)
                sens_filename = os.path.join(self.reduction_path, sens_file)
                fits.writeto(sens_filename, sensmap, overwrite=True)
                self.sensmap[conf] = sensmap

    def extract_longslit_arclamp(self):
        self.arclamp = {}
        for logitem in self.logtable:

            # select longslit mode
            if logitem['mode'] != 'longslit':
                continue

            if logitem['datatype'] != 'LAMP':
                continue

            ccdconf = self.get_ccdconf(logitem)
            conf = self.get_conf(logitem)

            filename = self.fileid_to_filename(logitem['fileid'])
            data = fits.getdata(filename)
            data = trim_rawdata(data)
            data = correct_overscan(data)
            data = data - self.bias[ccdconf]
            data = data / self.sensmap[conf]
            data = trim_longslit(data)

            ny, nx = data.shape
            halfwidth = 5
            spec = data[:, nx//2-halfwidth:nx//2+halfwidth].mean(axis=1)

            self.arclamp[logitem['fileid']] = spec

    def ident_longslit_wavelength(self):
        self.wave = {}
        self.ident = {}
        index_file = os.path.join(os.path.dirname(__file__),
                              'data/calib/wlcalib_yfosc.dat')

        for logitem in self.logtable:
            if logitem['mode']!='longslit' or logitem['datatype']!='LAMP':
                continue
            if logitem['fileid'] not in self.arclamp:
                continue

            fileid = logitem['fileid']
            lamp   = logitem['object']

            spec = self.arclamp[fileid]

            ref_data, linelist = select_calib_from_database(index_file,
                                lamp = lamp,
                                mode = logitem['mode'],
                                config = logitem['config'],
                                dateobs = logitem['dateobs'],
                                )
            ref_wave = ref_data['wavelength']
            ref_flux = ref_data['flux']

            #filename = os.path.join(os.path.dirname(__file__),
            #                        'data/linelist/{}.dat'.format(lamp))
            #linelist = Table.read(filename, format='ascii.fixed_width_two_line')
            linelist = linelist['wave_air', 'element', 'ion', 'source']

            window = 17
            deg = 4
            clipping = 3
            q_threshold = 5

            result = find_longslit_wavelength(
                    spec, ref_wave, ref_flux, (-50, 50),
                    linelist    = linelist,
                    window      = window,
                    deg         = deg,
                    q_threshold = q_threshold,
                    clipping    = clipping,
                    )

            allwave  = result['wavelength']
            linelist = result['linelist']
            stdwave  = result['std']
            fig_sol  = result['fig_solution']

            # save line-by-line fit figure
            fig_lbl_lst = result['fig_fitlbl']
            if len(fig_lbl_lst)==1:
                fig_lbl = fig_lbl_lst[0]
                title = 'Line-by-line fit of {} ({})'.format(fileid, lamp)
                fig_lbl.suptitle(title)
                figname = 'linefit_lbl_{}.png'.format(fileid)
                figfilename = os.path.join(self.reduction_path, figname)
                fig_lbl.savefig(figfilename)
                plt.close(fig_lbl)
            else:
                for ifig, fig_lbl in enumerate(fig_lbl_lst):
                    # add figure title
                    title = 'Line-by-line fit of {} ({}, {} of {})'.format(
                            fileid, lamp, ifig+1, len(fig_lbl_lst))
                    fig_lbl.suptitle(title)
                    figname = 'linefit_lbl_{}_{:02d}.png'.format(
                            fileid, ifig+1)
                    figfilename = os.path.join(self.reduction_path, figname)
                    fig_lbl.savefig(figfilename)
                plt.close(fig_lbl)

            # save wavelength solution figure
            # add title
            title = 'Wavelength Solution for {} ({})'.format(fileid, lamp)
            fig_sol.suptitle(title)
            figname = 'wlcalib_{}.png'.format(fileid)
            figfilename = os.path.join(self.reduction_path, figname)
            fig_sol.savefig(figfilename)
            plt.close(fig_sol)

            # prepare the wavelength calibrated arc lamp spectra
            newtable = Table([allwave, spec], names=['wavelength', 'flux'])

            ntotal = len(linelist)
            nused = sum(list(linelist['use']))

            # prepare the FITS header
            head = fits.Header()
            head['OBSERVAT'] = 'YNAO'
            head['TELESCOP'] = 'Lijiang 2.4m'
            head['INSTRUME'] = 'YFOSC'
            head['FILEID']   = fileid
            head['OBJECT']   = lamp
            head['EXPTIME']  = logitem['exptime']
            head['DATEOBS']  = logitem['dateobs']
            head['MODE']     = logitem['mode']
            head['CONFIG']   = logitem['config']
            head['SLIT']     = logitem['slit']
            head['BINNING']  = logitem['binning']
            head['GAIN']     = logitem['gain']
            head['RDSPEED']  = logitem['rdspeed']
            head['FITFUNC']  = 'GENGAUSSIAN'
            head['WINDOW']   = window
            head['FITDEG']   = deg
            head['CLIPPING'] = clipping
            head['QTHOLD']   = q_threshold
            head['WAVERMS']  = stdwave
            head['NTOTAL']   = ntotal
            head['NUSED']    = nused
            hdulst = fits.HDUList([
                        fits.PrimaryHDU(header=head),
                        fits.BinTableHDU(data=newtable),
                        fits.BinTableHDU(data=linelist),
                ])
            hdulst.writeto('wlcalib_{}.fits'.format(fileid),
                           overwrite=True)

            self.wave[fileid] = allwave
            self.ident[fileid] = linelist


    def find_longslit_distortion(self):

        self.distortion = {}

        for logitem in self.logtable:
            if logitem['mode']!='longslit' or logitem['datatype']!='LAMP':
                continue

            ccdconf = self.get_ccdconf(logitem)
            conf = self.get_conf(logitem)

            fileid = logitem['fileid']
            filename = self.fileid_to_filename(fileid)
            data = fits.getdata(filename)
            data = trim_rawdata(data)
            data = correct_overscan(data)
            data = data - self.bias[ccdconf]
            data = data / self.sensmap[conf]
            data = trim_longslit(data)

            allwave = self.wave[fileid]
            linelist = self.ident[fileid]

            distortion, fig1, fig3d = find_distortion(data,
                                        hwidth=5, disp_axis='y',
                                        linelist=linelist,
                                        deg=4, xorder=4, yorder=4)
            fig1.suptitle('Distortion of {}'.format(fileid))
            fig1.savefig('distortion_{}.pdf'.format(fileid))
            fig1.savefig('distortion_{}.png'.format(fileid))
            plt.close(fig1)
            #fig3d.suptitle('Distortion of {}'.format(fileid))
            fig3d.suptitle('YFOSC')
            fig3d.savefig('distortion3d_{}.pdf'.format(fileid))
            fig3d.savefig('distortion3d_{}.png'.format(fileid))
            plt.close(fig3d)

            # plot distortion map
            fig = distortion.plot(times=10)
            fig.suptitle('YFOSC', fontsize=13)
            fig.savefig('distortion_yfosc.pdf')
            fig.savefig('distortion_yfosc.png')
            plt.close(fig)
            newdata = distortion.correct_image(data)

            #fig = plt.figure()
            #ax1 = fig.add_subplot(121)
            #ax2 = fig.add_subplot(122)
            #ax1.imshow(data)
            #ax2.imshow(newdata)
            #plt.show()
            self.distortion[conf] = distortion


    def get_conf(self, logitem):
        return (logitem['mode'], logitem['config'],
                logitem['binning'], logitem['gain'], logitem['rdspeed'])

    def get_conf_string(self, conf):
        mode, config, binning, gain, rdspeed = conf
        return '{}_{}_{}_gain{:3.1f}_{}'.format(mode, config,
                                                binning, gain, rdspeed)

    def get_ccdconf(self, logitem):
        return (logitem['binning'], logitem['gain'], logitem['rdspeed'])

    def get_ccdconf_string(self, ccdconf):
        binning, gain, rdspeed = ccdconf
        return '{}_gain{:3.1f}_{}'.format(binning, gain, rdspeed)

    def fileid_to_filename(self, fileid):
        prefix = 'ljg2m401-yf01-'
        for fname in os.listdir(self.rawdata_path):
            if fname.startswith(prefix + str(fileid)):
                return os.path.join(self.rawdata_path, fname)
        raise ValueError

    def find_echelle_orders(self):

        self.echelle_coeff_lst = {}
        self.echelle_goodmask = {}

        for conf, flat_data in self.flat.items():
            if conf[0]!='echelle':
                continue

            # trim the image
            # 2023 data:
            #data = flat_data[:, 200:-800]
            # 2026 data:
            data = flat_data[:, 900:-100]


            # find the apertures
            result = find_echelle_apertures(data, 
                                scan_step=50, align_deg=3)
            coeff_lst = result[0]
            goodmask  = result[1]
            fig_orders = result[2]
            fig_section = result[3]

            conf_string = self.get_conf_string(conf)

            figfilename = 'echelle_orders_{}.png'.format(conf_string)
            fig_orders.savefig(figfilename)
            plt.close(fig_orders)

            figfilename = 'echelle_sections_{}.png'.format(conf_string)
            fig_section.savefig(figfilename)
            plt.close(fig_section)

            self.echelle_coeff_lst[conf] = coeff_lst
            self.echelle_goodmask[conf] = goodmask

    def get_echelle_sens(self):

        self.echelle_sens = {}
        for conf, flat_data in self.flat.items():
            if conf[0] != 'echelle':
                continue

            conf_string = self.get_conf_string(conf)

            echelle_coeff_lst = self.echelle_coeff_lst[conf]
            echelle_goodmask  = self.echelle_goodmask[conf]

            # trim the image
            # 2023 data:
            #data = flat_data[:, 200:-800]
            # 2026 data:
            data = flat_data[:, 900:-100]

            data = data.T
            ny, nx = data.shape
            allx = np.arange(nx)
            ally = np.arange(ny)

            yy, xx = np.mgrid[:ny:, :nx:]
            sensmap = np.ones_like(data, dtype=np.float32)

            allmask = np.zeros_like(data, dtype=bool)
            for iorder, coeff in enumerate(echelle_coeff_lst):
                win = 14
            
                cen_lst = np.polyval(coeff, allx)
                
                mask = (yy<cen_lst+win)*(yy>cen_lst-win)
                allmask += (yy<cen_lst+win+5)*(yy>cen_lst-win-5)

                # skip ghost orders
                if not echelle_goodmask[iorder]:
                    continue

                spec = (data*mask).sum(axis=0)/(win*2)

                m = np.ones_like(spec, dtype=bool)
                m2 = (cen_lst>0)*(cen_lst<ny)

                for i in range(3):
                    m = m*m2
                    coeff = np.polyfit(allx[m]/nx, np.log(spec[m]), deg=7)

                    res_lst = np.zeros(nx)
                    res_lst[m] = np.log(spec[m]) - np.polyval(coeff, allx[m]/nx)
                    std = res_lst[m].std()
                    newm = (res_lst > -3*std) * (res_lst < 3*std)
                    if newm.sum()==m.sum():
                        break
                    m = newm
                spec_sm = np.zeros(nx)
                spec_sm[m2] = np.exp(np.polyval(coeff, allx/nx)[m2])

                minidx, minvalue = get_local_minima(spec_sm, window=31)

                smooth_2d = np.tile(spec_sm, ny).reshape(ny, -1)
                negmask = smooth_2d<=0
                smooth_2d[negmask] = data[negmask]
                # mask is a 2-D mask array
                sensmap[mask] = (data/smooth_2d)[mask]
                #sensmap[mask] = (data/smooth_2d)[mask]
        #sensmap[:,m2][mask[:,m2]] = (data[:, m2]/smooth_2d)

            fits.writeto('sens_{}.fits'.format(conf_string),
                         sensmap, overwrite=True)

            self.echelle_sens[conf] = sensmap

    def extract_echelle_lamp(self):

        self.echelle_arclamp = {}

        nx = list(self.echelle_sens.values())[0].shape[1]

        # get datatype of echelle spectra
        echelle_spectype = get_echelle_spectype(nx)

        for logitem in self.logtable:

            if logitem['mode'] != 'echelle':
                continue

            if logitem['datatype'] != 'LAMP':
                continue

            ccdconf = self.get_ccdconf(logitem)
            conf = self.get_conf(logitem)

            fileid = logitem['fileid']
            filename = self.fileid_to_filename(fileid)
            data, header = fits.getdata(filename, header=True)
            data = correct_overscan(data)

            data = data - self.bias[ccdconf]

            # trim the image
            # 2023 data:
            #data = data[:, 200:-800]
            # 2026 data:
            data = data[:, 900:-100]

            # trim again
            data = data[1650:4250, :]

            # rotate image
            data = data.T

            data = data / self.echelle_sens[conf]

            ny, nx = data.shape
            allx = np.arange(nx)
            yy, xx = np.mgrid[:ny:, :nx:]

            echelle_coeff_lst = self.echelle_coeff_lst[conf]
            echelle_goodmask  = self.echelle_goodmask[conf]

            spec_lst = []
            aper = 0
            for iorder, coeff in enumerate(echelle_coeff_lst):
                win = 14
                if not echelle_goodmask[iorder]:
                    continue
                cen_lst = np.polyval(coeff, allx)
                mask = (yy<cen_lst+win)*(yy>cen_lst-win)
                spec = (data*mask).sum(axis=0)

                # pack to table
                row = (aper, 0,
                       allx,                            # x
                       cen_lst,                         # y
                       np.zeros(nx, dtype=np.float64),  # wavelength
                       spec,                            # flux
                       np.zeros(nx, dtype=np.float32),  # error
                       np.zeros(nx, dtype=np.float32),  # background
                       np.zeros(nx, dtype=np.int16),    # mask
                       )
                spec_lst.append(row)
                aper += 1

            spec_lst = np.array(spec_lst, dtype=echelle_spectype)
            
            hdulst = fits.HDUList([fits.PrimaryHDU(header=header),
                                   fits.BinTableHDU(data=spec_lst),
                                   ])
            hdulst.writeto('spec_{}.fits'.format(fileid), overwrite=True)

            self.echelle_arclamp[fileid] = spec_lst

    def ident_echelle_wavelength(self):
        self.echelle_wave = {}

        index_file = os.path.join(os.path.dirname(__file__),
                                  'data/calib/wlcalib_yfosc.dat')


        wlcalib_result_lst = {}

        for logitem in self.logtable:
            if logitem['mode']!='echelle' or logitem['datatype']!='LAMP':
                continue
            if logitem['fileid'] not in self.echelle_arclamp:
                continue

            fileid = logitem['fileid']
            lamp   = logitem['object']

            spec = self.echelle_arclamp[fileid]

            ref_spec, linelist = select_calib_from_database(index_file,
                                lamp = lamp,
                                mode = logitem['mode'],
                                config = logitem['config'],
                                dateobs = logitem['dateobs'],
                                )

            linelist = linelist['aperture', 'order', 'wavelength', 'element', 'ion']

            result = find_echelle_wavelength(spec, ref_spec, (-50,50), linelist,
                                             window=15, halfwidth=1.8,
                                             xdeg=4, ydeg=3, clipping=3,
                                             q_threshold=10)

            # save ccf figure
            fig_ccf = result['fig_ccf']
            figname = 'wlccf_{}.png'.format(fileid)
            figfilename = os.path.join(self.figpath, figname)
            fig_ccf.savefig(figfilename)
            plt.close(fig_ccf)

            # save line-by-line fitting figures
            fig_lbl_lst = result['fig_fitlbl']
            for ifig, fig_lbl in enumerate(fig_lbl_lst):
                figname = 'linefit_lbl_{}_{:02d}.png'.format(
                            fileid, ifig+1)
                figfilename = os.path.join(self.figpath, figname)
                fig_lbl.savefig(figfilename)
                plt.close(fig_lbl)

            # save wavelength solution figure
            fig_sol = result['fig_solution']
            title = '{} ({})'.format(fileid, lamp)
            fig_sol.suptitle(title)
            figname = 'wlcalib_{}.png'.format(fileid)
            figfilename = os.path.join('./', figname)
            fig_sol.savefig(figfilename)
            plt.close(fig_sol)

            wlcalib_result_lst[fileid] = result

        ## pick up the best result
        fileid_lst  = []
        norders_lst = []
        nlines_lst  = []
        std_lst     = []
        for fileid, result in sorted(wlcalib_result_lst.items()):
            fileid_lst.append(fileid)
            norders_lst.append(result['norders'])
            nlines_lst.append(result['nlines'])
            std_lst.append(result['std'])

        std_lst = np.array(std_lst)

        # find the calibfile with the most number of orders, lines, and least
        # std
        tab = Table()
        tab.add_column(fileid_lst, name='fileid')
        tab.add_column(norders_lst, name='norders')
        tab.add_column(nlines_lst, name='nlines')
        tab.add_column(std_lst, name='std')
        tab.add_column(1/std_lst, name='r_std')
        tab.sort(['norders', 'nlines', 'r_std'])

        # select the fileid with the largest number of orders
        adopted_fileid = tab[-1]['fileid']
        self.echelle_wave = wlcalib_result_lst[adopted_fileid]['wavelength']

    def extract_echelle_targets(self):
        func = lambda item: item['datatype']=='EXPOSE' and item['mode']=='echelle'
        logitem_lst = list(filter(func, self.logtable))
        for logitem in logitem_lst:
            fileid = logitem['fileid']
            print('* FileID: {} - 1d spectra extraction'.format(fileid))
            self.extract_echelle(logitem)

    def extract_echelle(self, logitem):

        ccdconf = self.get_ccdconf(logitem)
        conf = self.get_conf(logitem)

        fileid = logitem['fileid']
        filename = self.fileid_to_filename(fileid)
        data, header = fits.getdata(filename, header=True)
        data = correct_overscan(data)

        bias_data = self.bias[ccdconf]
        data = data - bias_data
        print('  - Bias corrected. mean={:.2f}'.format(bias_data.mean()))

        # trim the image
        # 2023 data:
        #data = data[:, 200:-800]
        # 2026 data:
        data = data[:, 900:-100]

        # trim again
        data = data[1650:4250, :]

        # rotate image
        data = data.T

        data = data / self.echelle_sens[conf]
        print('  - Flat corrected.')

        ny, nx = data.shape
        allx = np.arange(nx)
        ally = np.arange(ny)
        yy, xx = np.mgrid[:ny:, :nx:]

        echelle_coeff_lst = self.echelle_coeff_lst[conf]
        echelle_goodmask  = self.echelle_goodmask[conf]

        order_mask = np.zeros_like(data, dtype=bool)

        win = 16
        for coeff in echelle_coeff_lst:
            cen_lst = np.polyval(coeff, allx)
            mask = (yy<cen_lst+win) * (yy>cen_lst-win)
            order_mask += mask

        background = np.zeros_like(data, dtype=np.float32)
        fig = plt.figure()
        ax = fig.gca()
        for x in allx:
            section = data[:, x]
            m = order_mask[:, x]

            xdata = ally[~m]
            ydata = section[~m]

            mask = np.ones_like(xdata, dtype=bool)
            for i in range(5):
                c = np.polyfit(xdata[mask], ydata[mask], deg=3)
                yfit = np.polyval(c, xdata)
                res_lst = ydata - yfit
                std = res_lst[mask].std()
                newmask = (res_lst > -3*std) * (res_lst < 3*std)
                if newmask.sum()==mask.sum():
                    break
                mask = newmask
            background[:, x] = np.polyval(c, ally)

            if x%100==0:
                color = 'C{}'.format(x%99%10)
                ax.plot(ally[~m], section[~m]+x/5, '-',
                        lw=0.5, alpha=0.2, c=color)
                ax.plot(ally[~m][mask], section[~m][mask]+x/5, '-',
                        lw=0.5, alpha=1, c=color)
                ax.plot(ally, np.polyval(c, ally)+x/5, '--',
                        lw=0.5, c=color)

        background = median_filter(background, size=(9,5), mode='nearest')
        background = savgol_filter_2d(background, window_length=(21, 51),
                        order=3, mode='nearest')

        bkgdata = data*(~order_mask)

        # generate background figure
        fig1 = plt.figure(figsize=(15, 6), dpi=200)
        ax1  = fig1.add_axes([0.06, 0.13, 0.44, 0.87])
        ax2  = fig1.add_axes([0.53, 0.13, 0.44, 0.87])
        ax1c = fig1.add_axes([0.06, 0.1, 0.44, 0.02])
        ax2c = fig1.add_axes([0.53, 0.1, 0.44, 0.02])
        #ax1.imshow(bkgdata, vmin=np.percentile(bkgdata, 5),
        #                    vmax=np.percentile(bkgdata, 95))
        cax1 = ax1.imshow(data, cmap='gray', origin='lower',
                        vmin=np.percentile(data, 1),
                        vmax=np.percentile(data, 95))
        bbox = ax1.get_position()
        #ax1c.set_position([0.92, bbox.y0, 0.02, bbox.height])
        fig1.colorbar(cax1, cax=ax1c, orientation='horizontal')
        for coeff in echelle_coeff_lst:
            cen_lst = np.polyval(coeff, allx)
            upper = cen_lst + win
            m = (upper>0)*(upper<ny)
            ax1.plot(allx[m], upper[m], '-', lw=0.4, c='C0')
            lower = cen_lst - win
            m = (lower>0)*(lower<ny)
            ax1.plot(allx[m], lower[m], '-', lw=0.4, c='C0')
        ax1.set_xlim(0, nx-1)
        ax1.set_ylim(0, ny-1)
        cax2 = ax2.imshow(background, cmap='gray', origin='lower')
        bbox = ax2.get_position()
        #ax2c.set_position([0.92, bbox.y0, 0.02, bbox.height])
        cax2 = fig1.colorbar(cax2, cax=ax2c, orientation='horizontal')
        ax1.set_xlabel('X (pixel)')
        ax1.set_ylabel('Y (pixel)')
        ax2.set_xlabel('X (pixel)')
        #ax2.set_ylabel('Y (pixel)')
        ax2.set_yticklabels([])
        fig1.suptitle('Background for {} ({})'.format(fileid, logitem['object']))
        figname = 'background_{}.png'.format(fileid)
        fig1.savefig(figname)
        plt.close(fig1)

        # correct background
        data = data - background
        print('  - Background corrected. mean={:.2f}'.format(background.mean()))
        
        # get datatype of echelle spectra
        echelle_spectype = get_echelle_spectype(nx)

        # extract 1d sepectra

        spec_lst = []
        aper = 0
        for iorder, coeff in enumerate(echelle_coeff_lst):
            win = 14
            if not echelle_goodmask[iorder]:
                continue

            cen_lst = np.polyval(coeff, allx)
            mask = (yy<cen_lst+win)*(yy>cen_lst-win)
            spec = (data*mask).sum(axis=0)
            bkgspec = (background*mask).sum(axis=0)

            if aper not in self.echelle_wave:
                # aper excess the range of echelle_wave
                aper += 1
                continue

            order, wave = self.echelle_wave[aper]

            # pack to table
            row = (aper, order,
                   allx,                            # x
                   cen_lst,                         # y
                   wave,                            # wavelength
                   spec,                            # flux
                   np.zeros(nx, dtype=np.float32),  # error
                   bkgspec,                         # background
                   np.zeros(nx, dtype=np.int16),    # mask
                   )
            spec_lst.append(row)
            aper += 1

        spec_lst = np.array(spec_lst, dtype=echelle_spectype)

        hdulst = fits.HDUList([fits.PrimaryHDU(header=header),
                               fits.BinTableHDU(data=spec_lst),
                               ])
        filename = os.path.join(self.odspath,
                                'spec_{}.fits'.format(fileid))
        hdulst.writeto(filename, overwrite=True)
        print('  - 1D spectra saved as {}'.format(filename))


    def plot_bias(self, show=True, figname=None):
        for ccdconf, ccdimg in self.bias.items():
            fig = plt.figure(dpi=200, figsize=(8,8))
            ax1 = fig.gca()
            ax2 = ax1.twinx()
            vmin = np.percentile(ccdimg, 1)
            vmax = np.percentile(ccdimg, 99)
            ax1.imshow(ccdimg, vmin=vmin, vmax=vmax, cm='gray')
        if show:
            plt.show(fig)
