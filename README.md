I was told at an interview that companies like people who take initiative. I decided that since AI is the future, I should work to make the lives of companies and shareholders easier. Hiring managers at tech companies work really hard and I think that their job could be made easier. Introducing Bezotron9000, my robot that takes applicant resumes and throws them right in the trash. 



# Two parts: 

#resume scanning# :
  Using a webcam, the resumes get scanned, classified by type: its either a cs resume or a non-cs resume, or not a resume. T
  his gives different commands as to where to sort the papers. 
    # 5 parts:
  Capture (live_scan.py)
    Find the page (find_page): searches a shrunken copy of each frame for bright areas and edges forming a four-corner shape.
    Wait until still (Tracker): the corners must move less than 1.2% of the frame diagonal for 1 second. It keeps the sharpest frame.
    Flatten (page_image): perspective correction turns the page into an upright portrait image, 3300 px on the long side.
    Watch for changes (same_page): moving or swapping the page triggers a new read.
    
  Reading (scan_ocr.py)
    flatten evens out lighting and boosts contrast.
    deskew corrects tilt of up to 3°.
    ocr runs Tesseract, returning text, confidence and word count.
    
  Resume or not (judge.py)
    A logistic regression model looks at:
    single words and word pairs, weighted by TF-IDF
    whether there is an email, a phone number, and year ranges 
    
  CS or not (is_cs)
    These are fixed rules. Any one sends a resume to cs_bin; otherwise it goes to non_cs_bin
  Scoring:
    points assigned to cs related resumes based on experience, education, etc. not really 
    useful since all cs resumes get trashed just wanted to put in some different ml 

#robot
  Not done yet since alibaba parts dont ship very quickly. redesigned my other robot arm.
  upgraded the base to use a steppermotor and an actuator for the shoulder to fix the torque issue.
  Using a suction cup instead of a claw so that paper pickup is possible. 
