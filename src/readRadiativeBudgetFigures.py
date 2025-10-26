import os

def readProperties(propDict, propertyPath):
    propFile= open(propertyPath, "r" )
    for propLine in propFile:
        propDef= propLine.strip()
        if len(propDef) == 0:
            continue
        if propDef[0] in ( '!', '#' ):
            continue
        punctuation= [ propDef.find(c) for c in ':= ' ] + [ len(propDef) ]
        found= min( [ pos for pos in punctuation if pos != -1 ] )
        name= propDef[:found].rstrip()
        value= propDef[found:].lstrip(":= ").rstrip()
        propDict[name]= value
    propFile.close()
    return propDict

def readRadiativeBudgetFigures(filePath):
    stream = open(filePath, 'r')
    
    rbPerObject = dict()
    currentObjectName = ""
    currentObjectArray = None
    
    # Skip header line. Ideally, we should check the content of the header to ensure what is actually stored in the file...
    # Here, we assume that the format is [triIdx interc scatt emit abs intercBack scattBack emitBack absBack area]
    currentLine = stream.readline()
    
    currentLine = stream.readline()
    while currentLine:
        if currentLine.startswith("ObjectName:"):
            # Line defining the current object name (matching name of scene.scn)
            currentObjectName = currentLine.split(" ")[1].strip()
            rbPerObject[currentObjectName] = []
            currentObjectArray = rbPerObject[currentObjectName]
        else:
            # A triangle radiative budget line
            lineSplit = currentLine.split("\t")
            
            # First value is the triangle index
            triIdx = int(lineSplit[0])
            
            while triIdx >= len(currentObjectArray):
                currentObjectArray.append([])
            
            # The intercepted/scattered/emitted/absorbed energy. Last value is the area of the triangle
            for valueString in lineSplit[1:]:
                currentObjectArray[triIdx].append(float(valueString.strip()))
        
        currentLine = stream.readline()
    
    return rbPerObject

def computeExitanceRadiativeBudgetFigure(RBFfilePath, sceneSCNFilePath, targetFrontOpticalPropertyIndex, targetBackOpticalPropertyIndex):
    exitance = 0.
    rbPerObject = readRadiativeBudgetFigures(RBFfilePath)

    properties = dict()
    readProperties(properties, sceneSCNFilePath)

    for objectName, rbPerTriangle in rbPerObject.items():
        if ("scene.objects." + objectName + ".material") in properties:
            # Object is defined and we can recover its material/optical property
            materialName = properties["scene.objects." + objectName + ".material"]
            
            # Single Face
            if ("scene.materials." + materialName + ".opIndex") in properties:
                # Material is defined and has an associated optical property index
                if targetFrontOpticalPropertyIndex == int(properties["scene.materials." + materialName + ".opIndex"]):
                    # The associated optical property index is the one we are looking for
                    for rb in rbPerTriangle:
                        intercepted = rb[0]
                        area = rb[-1]
                        exitance += intercepted * area # * bands_width[i_band]
            # Double Face
            elif ("scene.materials." + materialName + ".type") in properties and properties["scene.materials." + materialName + ".type"] == "twosided":
                frontMaterialName = properties["scene.materials." + materialName + ".frontmaterial"]
                backMaterialName = properties["scene.materials." + materialName + ".backmaterial"]
                
                if ("scene.materials." + frontMaterialName + ".opIndex") in properties and ("scene.materials." + backMaterialName + ".opIndex") in properties:
                    if targetFrontOpticalPropertyIndex == int(properties["scene.materials." + frontMaterialName + ".opIndex"]) and targetBackOpticalPropertyIndex == int(properties["scene.materials." + backMaterialName + ".opIndex"]):
                        # The associated optical property index is the one we are looking for
                        for rb in rbPerTriangle:
                            intercepted = rb[0]
                            area = rb[-1]
                            exitance += intercepted * area # * bands_width[i_band]
            
    return exitance

if __name__ == '__main__':
# Example
    RBFfilePath = "./TEST/BAND0/RADIATIVE_BUDGET/ITERX/RadiativeBudgetFigures.txt"
    sceneSCNFilePath = "./TEST/scene.scn"
    targetFrontOpticalPropertyIndex = 3
    targetBackOpticalPropertyIndex = 2

#PHASE_BOX_ID_in = 2
#PHASE_BOX_ID_out = 3

    exitance = computeExitanceRadiativeBudgetFigure(RBFfilePath, sceneSCNFilePath, targetFrontOpticalPropertyIndex, targetBackOpticalPropertyIndex)
    print(exitance)
