from flask import Flask, render_template
from flask import request
import os
import numpy as np
from skimage import io
from skimage.transform import resize
import tensorflow as tf
import joblib
from keras.models import load_model
from keras.models import model_from_json

#Refrain tensorflow from using gpu
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

app = Flask(__name__)

#Set paths
BASE_PATH = os.getcwd()
UPLOAD_PATH = os.path.join(BASE_PATH, 'static/upload/')
MODELS_PATH = os.path.join(BASE_PATH, 'static/models/')


#Predefined values
all_cats=['Shoes','Clothing','Bags']

all_subcats =['Ankleboots','Boots','Espadrilles','Heels','Sandals','Trainers', 'Balletflats',
              'Mulesclogs','Laceups','Flats','Poloshirts','Shirts','Tops','Tshirts', 'Knitwear',
              'Coats','Trenchcoats','Jackets','Bikerjackets','Jeans','Trousers','Suits','Jumpsuits', 
              'Shorts','Skirts','Dresses','Swimwear','Lingerie','Backpacks','Clutchbags','Crossbodybags',
			  'Handbags', 'Totes', 'Travelbags', 'Satchels']

all_cols = ['Anthracite','Beige','Black','Blue','Brown','Burgundy','Camel','Ecru',
			  'Gold','Green','Grey','Khaki','Metallic','Multicolour','Navy','Orange',
			  'Pink','Purple','Red','Silver','Turquoise','White','Yellow']
			  
all_mats = ['Leather','Cotton','Cloth','Polyester','Wool','Synthetic','Suede', 
				 'Silk','Patent Leather','Denim','Viscose','Rubber','Velvet','Lycra','Linen', 
				 'Exotic','Fur','Cashmere','Plastic','Polyamide','Glitter','Vegan', 
				 'Tweed','Lace','Ponystyle','Faux','Wicker','Spandex','Metal','Sponge']

all_brnds = ['APC', 'Acne Studios', 'Adidas', 'Alaïa', 'Alexander McQueen', 'Alexander Wang', 'Ami', 'Anine Bing', 'Balenciaga',
             'Bally', 'Balmain', 'Berluti', 'Bottega Veneta', 'Brunello Cucinelli', 'Burberry', 'Calvin Klein', 'Celine', 'Chanel', 'Chloé',
             'Christian Louboutin', 'Claudie Pierlot', 'Coach', 'Comme Des Garcons', 'Diane Von Furstenberg', 'Dior', 'Dior Homme', 'Dolce & Gabbana',
             'Dries Van Noten', 'Dsquared2', 'Elisabetta Franchi', 'Fendi', 'Fratelli Rossetti', 'Ganni', 'Givenchy', 'Golden Goose', 'Gucci', 'H&M',
             'Helmut Lang', 'Hermès', 'Iro', 'Isabel Marant', 'Isabel Marant Etoile', 'Issey Miyake', 'Jacquemus', 'Jean Paul Gaultier', 'Jil Sander',
             'Jimmy Choo', 'Joseph', 'Kenzo', 'Lacoste', "Levi's", "Levi's Vintage Clothing", 'Loewe', 'Loro Piana', 'Louis Vuitton', 'MM6', 'MSGM',
             'Maison Martin Margiela', 'Maje', 'Marc Jacobs', 'Marni', 'Max Mara', 'Michael Kors', 'Missoni', 'Miu Miu', 'Moncler', 'Moschino', 'Mulberry',
             'Neil Barrett', 'Nike', 'Off-White', 'Polo Ralph Lauren', 'Prada', 'Proenza Schouler', 'Ralph Lauren', 'Rouje', 'Saint Laurent', 'Salvatore Ferragamo',
             'Sandro', 'See by Chloé', 'Sonia Rykiel', 'Stella McCartney', 'Stone Island', 'Supreme', 'Sézane', 'The Kooples', "Tod's", 'Valentino Garavani', 'Versace',
             'Vivienne Westwood', 'Yohji Yamamoto', 'Yves Saint Laurent', 'Zadig & Voltaire', 'Zara', 'Zimmermann']
             
#Model initialization
adam = tf.keras.optimizers.Adam(0.00001)

#Load the models and label encoders for the classifier, color and materials
json_file = open(os.path.join(MODELS_PATH, 'model_classifier.json'), 'r')
loaded_model_class= json_file.read()
json_file.close()
classifier = model_from_json(loaded_model_class)
classifier.load_weights(os.path.join(MODELS_PATH, 'classifier_weights.h5'))


json_file = open(os.path.join(MODELS_PATH, 'model_color.json'), 'r')
loaded_model_clr= json_file.read()
json_file.close()
color_model = model_from_json(loaded_model_clr)
color_model.load_weights(os.path.join(MODELS_PATH, 'colors_weights.h5'))

json_file = open(os.path.join(MODELS_PATH, 'model_material.json'), 'r')
loaded_model_mat= json_file.read()
json_file.close()
material_model = model_from_json(loaded_model_mat)
material_model.load_weights(os.path.join(MODELS_PATH, 'materials_weights.h5'))

json_file = open(os.path.join(MODELS_PATH, 'model_brand.json'), 'r')
loaded_model_brnd= json_file.read()
json_file.close()
brand_model = model_from_json(loaded_model_brnd)
brand_model.load_weights(os.path.join(MODELS_PATH, 'brands_weights.h5'))

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == "POST":
        upload_file = request.files['image_name']
        filename = upload_file.filename
        print('Uploaded Image: {}'.format(filename))
        ext = filename.split('.')[-1]
        if ext.lower() in ['png', 'jpg', 'jpeg']:
            path_save = os.path.join(UPLOAD_PATH, filename)
            upload_file.save(path_save)

            results = pipeline_model(path_save, classifier, 
                                     color_model, material_model,
                                     brand_model, ext.lower())
            print('Top k Predicted Category, Subcategories, Colors, Materials: {}\n'.format(results))
            results['all_cats']=all_cats
            results['all_subcats']=all_subcats
            results['all_cols']=all_cols
            results['all_mats']=all_mats
            results['all_brnds']=all_brnds
            return render_template('upload.html', fileupload=True, data=results, image_fname=filename)
        else:
            print('Use only Files with .png, .jpg, or .jpeg')
            return render_template('upload.html')

    else:
        return render_template('upload.html', fileupload=False)

def pipeline_model(img_path, mdl_class, 
                    mdl_colr, mdl_mat,
                    mdl_brnd, ext):


    results={}
    img=io.imread(img_path)

    #-------------for Classifier-------------------------#
    labels = {0: 'Ankleboots', 4: 'Boots', 9: 'Espadrilles', 12: 'Heels', 21: 'Sandals', 30: 'Trainers', 2: 'Balletflats', 19: 'Mulesclogs', 
              17: 'Laceups', 10: 'Flats', 20: 'Poloshirts', 23: 'Shirts', 28: 'Tops', 34: 'Tshirts', 16: 'Knitwear', 6: 'Coats', 32: 'Trenchcoats', 
              13: 'Jackets', 3: 'Bikerjackets', 14: 'Jeans', 33: 'Trousers', 26: 'Suits', 15: 'Jumpsuits', 24: 'Shorts', 25: 'Skirts', 8: 'Dresses', 
              27: 'Swimwear', 18: 'Lingerie', 1: 'Backpacks', 5: 'Clutchbags', 7: 'Crossbodybags', 11: 'Handbags', 29: 'Totes', 31: 'Travelbags', 22: 'Satchels'}
    img_class = resize(img, (227, 227))
    img_class = (img_class*255).astype(np.uint8)
    img_class = np.array(img_class)
    if ext == 'png':
        img_class = img_class[:,:,:3]
    dist=mdl_class.predict(np.expand_dims(img_class, axis=0))
    indxs, vals = tf.nn.top_k(dist, k=3)
    vals = np.array(vals)
    preds=[labels[k] for k in list(vals[0].tolist())]
    shoes=['Ankleboots','Boots','Espadrilles','Heels',
                          'Sandals','Trainers', 'Balletflats','Mulesclogs', 'Laceups', 'Flats']
    clothing=['Poloshirts','Shirts','Tops','Tshirts', 'Knitwear',
                             'Coats', 'Trenchcoats', 'Jackets', 'Bikerjackets', 
                             'Jeans', 'Trousers', 'Suits', 'Jumpsuits', 
                             'Shorts', 'Skirts', 'Dresses', 'Swimwear', 'Lingerie']

    if preds[0] in shoes:
        results['Category']=['Shoes']
    elif preds[0] in clothing:
        results['Category']=['Clothing']
    else:
        results['Category']=['Bags']

    results['Subcategory']={'1st Prediction': preds[0], '2nd Prediction': preds[1], '3rd Prediction': preds[2]}

    #------------For color model-------------------------#
    labels = {0: 'Anthracite', 1: 'Beige', 2: 'Black', 3: 'Blue', 4: 'Brown', 5: 'Burgundy', 6: 'Camel', 7: 'Ecru', 
              8: 'Gold', 9: 'Green', 10: 'Grey', 11: 'Khaki', 12: 'Metallic', 13: 'Multicolour', 14: 'Navy', 15: 'Orange', 
              16: 'Pink', 17: 'Purple', 18: 'Red', 19: 'Silver', 20: 'Turquoise', 21: 'White', 22: 'Yellow'}
    img_colr = resize(img, (227, 227))
    img_colr = (img_colr*255).astype(np.uint8)
    img_colr = np.array(img_colr)
    if ext == 'png':
        img_colr = img_colr[:,:,:3]
    dist=mdl_colr.predict(np.expand_dims(img_colr, axis=0))
    indxs, vals = tf.nn.top_k(dist, k=3)
    vals = np.array(vals)
    preds=[labels[k] for k in list(vals[0].tolist())]
    results['Color']={'1st Prediction': preds[0], '2nd Prediction': preds[1], '3rd Prediction': preds[2]}

    #-----------For material model-----------------------#
    labels = {9: 'Leather', 2: 'Cotton', 1: 'Cloth', 16: 'Polyester', 29: 'Wool', 23: 'Synthetic', 22: 'Suede', 19: 'Silk', 
              13: 'Patent Leather', 3: 'Denim', 27: 'Viscose', 18: 'Rubber', 26: 'Velvet', 11: 'Lycra', 10: 'Linen', 4: 'Exotic', 
              6: 'Fur', 0: 'Cashmere', 14: 'Plastic', 15: 'Polyamide', 7: 'Glitter', 25: 'Vegan', 24: 'Tweed', 8: 'Lace', 17: 'Ponystyle', 
              5: 'Faux', 28: 'Wicker', 20: 'Spandex', 12: 'Metal', 21: 'Sponge'}
    img_mat = resize(img, (227, 227))
    img_mat = (img_mat*255).astype(np.uint8)
    img_mat = np.array(img_mat)
    if ext == 'png':
        img_mat = img_mat[:,:,:3]
    dist=mdl_mat.predict(np.expand_dims(img_mat, axis=0))
    indxs, vals = tf.nn.top_k(dist, k=3)
    vals = np.array(vals)
    preds=[labels[k] for k in list(vals[0].tolist())]
    results['Material']={'1st Prediction': preds[0], '2nd Prediction': preds[1], '3rd Prediction': preds[2]}
    
    #------------For Brands Model-----------------------#
    labels = {0: 'APC', 1: 'Acne Studios', 2: 'Adidas', 3: 'Alaïa', 4: 'Alexander McQueen', 5: 'Alexander Wang', 6: 'Ami', 7: 'Anine Bing', 
              8: 'Balenciaga', 9: 'Bally', 10: 'Balmain', 11: 'Berluti', 12: 'Bottega Veneta', 13: 'Brunello Cucinelli', 14: 'Burberry', 
              15: 'Calvin Klein', 16: 'Celine', 17: 'Chanel', 18: 'Chloé', 19: 'Christian Louboutin', 20: 'Claudie Pierlot', 21: 'Coach', 
              22: 'Comme Des Garcons', 23: 'Diane Von Furstenberg', 24: 'Dior', 25: 'Dior Homme', 26: 'Dolce & Gabbana', 27: 'Dries Van Noten', 
              28: 'Dsquared2', 29: 'Elisabetta Franchi', 30: 'Fendi', 31: 'Fratelli Rossetti', 32: 'Ganni', 33: 'Givenchy', 34: 'Golden Goose', 
              35: 'Gucci', 36: 'H&M', 37: 'Helmut Lang', 38: 'Hermès', 39: 'Iro', 40: 'Isabel Marant', 41: 'Isabel Marant Etoile', 42: 'Issey Miyake', 
              43: 'Jacquemus', 44: 'Jean Paul Gaultier', 45: 'Jil Sander', 46: 'Jimmy Choo', 47: 'Joseph', 48: 'Kenzo', 49: 'Lacoste', 50: "Levi's", 
              51: "Levi's Vintage Clothing", 52: 'Loewe', 53: 'Loro Piana', 54: 'Louis Vuitton', 55: 'MM6', 56: 'MSGM', 57: 'Maison Martin Margiela', 
              58: 'Maje', 59: 'Marc Jacobs', 60: 'Marni', 61: 'Max Mara', 62: 'Michael Kors', 63: 'Missoni', 64: 'Miu Miu', 65: 'Moncler', 66: 'Moschino', 
              67: 'Mulberry', 68: 'Neil Barrett', 69: 'Nike', 70: 'Off-White', 71: 'Polo Ralph Lauren', 72: 'Prada', 73: 'Proenza Schouler', 74: 'Ralph Lauren', 
              75: 'Rouje', 76: 'Saint Laurent', 77: 'Salvatore Ferragamo', 78: 'Sandro', 79: 'See by Chloé', 80: 'Sonia Rykiel', 81: 'Stella McCartney', 82: 'Stone Island', 
              83: 'Supreme', 84: 'Sézane', 85: 'The Kooples', 86: "Tod's", 87: 'Valentino Garavani', 88: 'Versace', 89: 'Vivienne Westwood', 90: 'Yohji Yamamoto', 91: 'Yves Saint Laurent', 
              92: 'Zadig & Voltaire', 93: 'Zara', 94: 'Zimmermann'}
    img_brnd = resize(img, (227, 227))
    img_brnd = (img_brnd*255).astype(np.uint8)
    img_brnd = np.array(img_brnd)
    if ext == 'png':
        img_brnd = img_brnd[:,:,:3]
    dist=mdl_brnd.predict(np.expand_dims(img_brnd, axis=0))
    indxs, vals = tf.nn.top_k(dist, k=3)
    vals = np.array(vals)
    preds=[labels[k] for k in list(vals[0].tolist())]
    results['Brand']={'1st Prediction': preds[0], '2nd Prediction': preds[1], '3rd Prediction': preds[2]}

    return results

if __name__=="__main__":
    app.run(debug=True)