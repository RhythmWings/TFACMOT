import numpy as np
from shapely.geometry import MultiLineString, box
from shapely import affinity



def diou_cost(dets, preds):

    det_len = len(dets)
    pred_len = len(preds)
    dets = dets[:, 0, :]  #n*10

    det_x, det_y, det_z = dets[:, 0].reshape(det_len, 1), dets[:, 1].reshape(det_len, 1), dets[:, 2].reshape(det_len, 1)
    pred_x, pred_y, pred_z = preds[:, 0].reshape(1, pred_len), preds[:, 1].reshape(1, pred_len), preds[:, 2].reshape(1, pred_len)
    det_w, det_h, det_l = dets[:, 3].reshape(det_len, 1), dets[:, 4].reshape(det_len, 1), dets[:, 5].reshape(det_len, 1)
    pred_w, pred_h, pred_l = preds[:, 3].reshape(1, pred_len), preds[:, 4].reshape(1, pred_len), preds[:, 5].reshape(1, pred_len)
    det_ry = dets[:, 8].reshape(det_len, 1)
    pred_ry = preds[:, 8].reshape(1, pred_len)
    det_volume = det_w * det_h * det_l
    pred_volume = pred_w * pred_h * pred_l

    det_ls = MultiLineString([[0, det_z - det_h/2], [0, det_z + det_h/2]])
    print(det_ls.shape)
    pred_ls = MultiLineString([[0, pred_z - pred_h/2], [0, pred_z + pred_h/2]])

    '''get coordinates of lower left corner and upper right corner'''
    det_x1, det_x2 = np.tile(det_x - det_w / 2, pred_len), np.tile(det_x + det_w / 2, pred_len)
    det_y1, det_y2 = np.tile(det_y - det_l / 2, pred_len), np.tile(det_y + det_l / 2, pred_len)
    det_z1, det_z2 = np.tile(det_z - det_h / 2, pred_len), np.tile(det_z + det_h / 2, pred_len)
    pred_x1, pred_x2 = np.tile(pred_x - pred_w / 2, (det_len, 1)), np.tile(pred_x + pred_w / 2, (det_len, 1))
    pred_y1, pred_y2 = np.tile(pred_y - pred_l / 2, (det_len, 1)), np.tile(pred_y + pred_l / 2, (det_len, 1))
    pred_z1, pred_z2 = np.tile(pred_z - pred_h / 2, (det_len, 1)), np.tile(pred_z + pred_h / 2, (det_len, 1))


    '''get overlap area volume'''
    x_min = np.clip(det_x1, a_min=pred_x1, a_max=None)
    y_min = np.clip(det_y1, a_min=pred_y1, a_max=None)
    z_min = np.clip(det_z1, a_min=pred_z1, a_max=None)
    x_max = np.clip(det_x2, a_min=None, a_max=pred_x2)
    y_max = np.clip(det_y2, a_min=None, a_max=pred_y2)
    z_max = np.clip(det_z2, a_min=None, a_max=pred_z2)

    inter_volume = np.clip( x_max - x_min, a_min=0.0, a_max=None) * np.clip(y_max - y_min, a_min=0.0,a_max=None) * np.clip(z_max - z_min,a_min=0.0, a_max=None)
    iou_3d = np.clip(inter_volume / (det_volume + pred_volume - inter_volume + 1e-16), a_min=1e-4, a_max=None)
    #alpha_iou_3d = (1 - np.power(iou_3d, alpha)) / alpha
    #print('iou_3d:', iou_3d)

    # diou add center
    # inter_diag
    inter_diag = (det_x - pred_x) ** 2 + (det_y - pred_y) ** 2 + (det_z - pred_z) ** 2
    #print('inter_diag:', inter_diag)

    # outer_diag

    ox1 = np.minimum(det_x1, pred_x1)
    oy1 = np.minimum(det_y1, pred_y1)
    oz1 = np.minimum(det_z1, pred_z1)
    ox2 = np.maximum(det_x2, pred_x2)
    oy2 = np.maximum(det_y2, pred_y2)
    oz2 = np.maximum(det_z2, pred_z2)

    outer_diag = (ox1 - ox2) ** 2 + (oy1 - oy2) ** 2 + (oz1 - oz2) ** 2

    #Diou = np.power(iou_3d, 1/3) - inter_diag / outer_diag
    Diou = iou_3d - inter_diag / outer_diag
    #print('1:', Diou)
    Diou = np.clip(Diou, a_min=-1.0, a_max=1.0)
    #print('2:', Diou)
    dis = np.sqrt(inter_diag) * (1-Diou)
    #print('dis:', dis)

    return np.array(Diou)

def ncd_cost(dets, preds, dis):

    det_len = len(dets)
    pred_len = len(preds)
    dets = dets[:, 0, :]  #n*10

    det_x, det_y, det_z = dets[:, 0].reshape(det_len, 1), dets[:, 1].reshape(det_len, 1), dets[:, 2].reshape(det_len, 1)
    pred_x, pred_y, pred_z = preds[:, 0].reshape(1, pred_len), preds[:, 1].reshape(1, pred_len), preds[:, 2].reshape(1, pred_len)
    det_w, det_h, det_l = dets[:, 3].reshape(det_len, 1), dets[:, 4].reshape(det_len, 1), dets[:, 5].reshape(det_len, 1)
    pred_w, pred_h, pred_l = preds[:, 3].reshape(1, pred_len), preds[:, 4].reshape(1, pred_len), preds[:, 5].reshape(1, pred_len)

    '''get coordinates of eight corners'''
    det_xc = np.array([[np.tile(det_x - det_w / 2, pred_len), np.tile(det_x + det_w / 2, pred_len)]])
    det_yc = np.array([[np.tile(det_y - det_l / 2, pred_len), np.tile(det_y + det_l / 2, pred_len)]])
    det_zc = np.array([[np.tile(det_z - det_h / 2, pred_len), np.tile(det_z + det_h / 2, pred_len)]])
    pred_xc = np.array([[np.tile(pred_x - pred_w / 2, (det_len, 1)), np.tile(pred_x + pred_w / 2, (det_len, 1))]])
    pred_yc = np.array([[np.tile(pred_y - pred_l / 2, (det_len, 1)), np.tile(pred_y + pred_l / 2, (det_len, 1))]])
    pred_zc = np.array([[np.tile(pred_z - pred_h / 2, (det_len, 1)), np.tile(pred_z + pred_h / 2, (det_len, 1))]])

    '''calculate max dis of eight corners'''
    n = 0
    cornerdis = np.zeros((det_len, pred_len, 8))
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                cornerdis[:, :, n] = np.sqrt((det_xc[0, i, :, :] - pred_xc[0, i, :, :]) ** 2 + (det_yc[0, j, :, :] - pred_yc[0, j, :, :]) ** 2 + (det_zc[0, k, :, :] - pred_zc[0, k, :, :]) ** 2)
                n = n + 1

    cornerdis = np.max(cornerdis, axis = 2)

    #print('cornerdis:', cornerdis)
    #print('dis:', dis)
    alpha = 1
    ncd_cost = 1 - np.divide(dis, cornerdis, where=True)

    MIN = 1
    MAX = 5
    data_max = np.max(np.max(ncd_cost))
    data_min = np.min(np.min(ncd_cost))
    ncd_cost = MIN + (MAX-MIN)/(data_max - data_min) * (ncd_cost - data_min)
    #ncd_cost = np.clip(ncd_cost, a_min=1, a_max=None)
    ncd_cost = dis * ncd_cost * alpha
    #print('ncd_cost:', ncd_cost)

    return ncd_cost