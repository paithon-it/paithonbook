---
titolo_ricerca: "Transformer: traduzione e analisi del sentimento"
descrizione: "Due esempi concreti di Transformer al lavoro: tradurre una frase
  da una lingua all'altra e capire se una recensione è entusiasta o delusa."
---
# Esempi pratici

Vediamo all'opera i Transformer su due compiti concreti: tradurre una frase da
una lingua all'altra e stabilire se una recensione è entusiasta o delusa. Sono
compiti che si incontrano ogni giorno senza farci caso, ad esempio nel tasto
"traduci" sotto un post o nel termometro delle recensioni di un prodotto.

Per affrontarli non serve addestrare niente da zero, perché qualcun altro ha
già svolto la parte più costosa del lavoro. Ha preso una di queste reti, con i
parametri ancora inizializzati a caso, e l'ha addestrata per giorni interi su
enormi quantità di testo, con molti processori che lavoravano in parallelo. Poi
ne ha pubblicato i pesi, che si possono scaricare e usare in poche righe di
codice. Una rete i cui parametri sono già stati ottimizzati su un grande corpus
si chiama modello **pre-addestrato** (*pre-trained*). Il catalogo di questi
modelli si trova sul sito di Hugging Face, e la libreria che li carica e li
esegue si chiama `transformers` {cite}`wolf2020transformers`. La libreria si
basa su {doc}`PyTorch </PyTorch/overview>`, lo strumento con cui si
costruiscono le reti.

## Traduzione automatica

La traduzione è il compito per cui il Transformer è nato, ed è anche quello con
cui la {doc}`sezione sulla struttura del Transformer <architettura>` lo ha
presentato. L'encoder legge la frase di partenza e il decoder compone quella
d'arrivo; ogni volta che produce una parola, il decoder torna a guardare la
frase originale con la cross-attention della {doc}`sezione sull'attenzione
<attenzione>`. In questo scambio il decoder formula le query («che cosa mi
serve adesso?»), mentre dall'encoder vengono le chiavi e i valori con cui si
risponde.

`````{tab} Elementare
Segui il viaggio della frase "The cat sits on the mat". Per prima cosa la frase
viene spezzata in mattoncini, cioè in parole intere o in pezzi di parola, che si
chiamano *token*. Poi l'encoder la legge tutta e riscrive la lista di numeri di
ogni token, in modo che tenga conto anche delle parole che gli stanno intorno.
A quel punto il decoder comincia a scrivere in italiano, una parola alla volta.
Quando deve produrre "gatto", il suo evidenziatore, cioè l'attenzione, punta su
"cat"; quando produce "siede", punta su "sits". [Il modello somiglia più a un
traduttore che legge tutta la frase, la capisce e la riscrive]{.pt-matita},
che a un dizionario che sostituisce le parole una per una.

La differenza fra i due si vede bene con una parola ambigua. In inglese "bank"
vuol dire sia la banca sia la riva del fiume. Nella frase "The cat sits on the
river bank" il modello scrive "sulla riva del fiume", perché accanto a "bank"
c'era la parola "river" e l'attenzione l'ha vista. Se invece il contesto manca,
come in "The cat sits on the bank", il modello sceglie il significato più
comune, "sulla banca", e può sbagliare.
`````

`````{tab} Superiore
Consideriamo tre frasi tradotte da un modello encoder-decoder pre-addestrato
della famiglia OPUS-MT (Università di Helsinki), che si scarica da Hugging Face:

```{code-block} python
:class: pt-lento

# pt-lento non per il tempo, ma per i 343 MB di pesi da scaricare la prima
# volta: dopo, il modello resta nella cache locale.
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# modello encoder-decoder pre-addestrato inglese -> italiano (su PyTorch)
nome = "Helsinki-NLP/opus-mt-en-it"
tokenizzatore = AutoTokenizer.from_pretrained(nome)
# i pesi in safetensors, un formato di soli tensori che non passa da pickle
# (per trovarli serve la rete, anche quando sono già nella cache locale)
modello = AutoModelForSeq2SeqLM.from_pretrained(nome, use_safetensors=True)

for frase in ["The cat sits on the mat.",
              "The cat sits on the bank.",
              "The cat sits on the river bank."]:
    ingresso = tokenizzatore(frase, return_tensors="pt")  # testo -> token
    uscita = modello.generate(**ingresso, max_new_tokens=40)  # autoregressiva
    print(tokenizzatore.decode(uscita[0], skip_special_tokens=True))
```

```text
Il gatto si siede sul tappetino.
Il gatto si siede sulla banca.
Il gatto si siede sulla riva del fiume.
```

La terza frase è un esempio di disambiguazione del senso. Un dizionario elenca
entrambi i significati di «bank» e lascia la scelta a chi legge, mentre [qui è
il modello a decidere, in funzione del contesto]{.pt-matita}. Senza «river»,
infatti, la traduzione diventa «Il gatto si siede sulla banca», con il
significato più comune. È il comportamento che ci si aspetta se l'attenzione
costruisce la rappresentazione di «bank» tenendo conto anche degli altri token
della frase.

Il codice esegue tre passaggi. La tokenizzazione trasforma la frase in una
sequenza di identificativi di token. L'inferenza, affidata a `generate`, usa
l'encoder e il decoder del Transformer e genera la traduzione un token alla
volta, in modo autoregressivo e con la maschera causale. La decodifica, infine,
riporta gli identificativi al testo. La libreria offre anche una scorciatoia,
`pipeline`, che riunisce i tre passaggi in una sola riga: l'esempio sulle
recensioni la usa, mentre in quello sulla traduzione i passaggi sono scritti
uno per uno.

Il modello caricato è un `nn.Module` di PyTorch come quelli della
{doc}`sezione sui moduli </PyTorch/moduli>`, e con
`modello.named_parameters()` se ne possono ispezionare i parametri strato per
strato. Le teste di attenzione non vi compaiono separate: in ogni strato le
proiezioni delle query, delle chiavi e dei valori sono una matrice ciascuna, e
ogni testa ne usa una parte.
`````

## Analisi del sentimento: il termometro delle recensioni

Il secondo compito è riconoscere l'umore di chi scrive, e prende il nome di
analisi del sentimento (*sentiment analysis*). Su di essa si basa, ad esempio,
la percentuale di clienti soddisfatti che compare sotto un prodotto in vendita.

In questo compito il Transformer non genera nulla: *capisce* la recensione e le
assegna un voto da una a cinque stelle, come farebbe un cliente su un sito di
recensioni. Basta quindi il solo encoder, la parte del modello che legge:
quando la risposta è un voto e non una frase, il decoder non serve e
aggiungerebbe soltanto calcolo. Un modello costruito in questo modo si dice
**encoder-only** («solo encoder»), e il suo capostipite è BERT.

`````{tab} Elementare
"Mi è piaciuto moltissimo questo prodotto!" e "Una delusione totale": per te è
ovvio quale delle due recensioni è entusiasta e quale delusa, e ormai lo è
anche per la macchina. La macchina legge la frase intera con l'attenzione,
invece di contare quante parole positive e quante negative contiene. Aziende e
ricercatori la usano per misurare in pochi secondi l'umore di migliaia di
recensioni o di commenti, un lavoro che a mano richiederebbe settimane.

Le stelle possibili sono cinque, e la macchina non si limita a indicarne una.
Ha cento gettoni di fiducia, li distribuisce sulle cinque caselle e poi
annuncia la casella in cui ne ha messi di più. L'annuncio è soltanto il
nome di una casella, e può nascondere situazioni molto diverse. Ottanta gettoni
su una casella e venti sparsi sulle altre, oppure due caselle in testa a pochi
gettoni l'una dall'altra, producono lo stesso identico annuncio.

[Per questo, chiedere alla macchina quanti gettoni ha messo su ogni casella
permette di distinguere la macchina sicura da quella in bilico]{.pt-matita}.
Anche ottanta gettoni su una casella, però, non vogliono dire che la macchina
abbia ragione ottanta volte su cento: se la sua sicurezza sia giustificata lo
si scopre soltanto mettendola alla prova su frasi di cui si conosce già la
risposta.

Con le frasi facili tutti indovinano, e quanto una macchina abbia capito
davvero si vede sulle altre. In italiano il caso classico è il complimento detto
negando il contrario, come "non è affatto male": nessuna delle sue parole è un
elogio, eppure la frase intera lo è. Su questa frase la macchina sbaglia: mette
poco più di un terzo dei gettoni sulla casella delle due stelle, il voto di una
recensione scontenta, e appena meno su quella delle tre. È indecisa, ma fra due
risposte entrambe sbagliate: le quattro e le cinque stelle, che sarebbero la
lettura giusta di un complimento, ricevono insieme sette gettoni su cento.
`````

`````{tab} Superiore
```{code-block} python
:class: pt-lento

# come sopra, e qui il modello da scaricare è di 669 MB.
from transformers import pipeline

# modello multilingue (italiano compreso) che assegna da 1 a 5 stelle.
# top_k=None restituisce TUTTE le classi, non solo la vincente: senza
# questo si vedrebbe solo l'argmax, e l'argmax qui nasconde il fatto.
giudice = pipeline("sentiment-analysis",
                   model="nlptown/bert-base-multilingual-uncased-sentiment",
                   top_k=None)

recensioni = [
    "Mi è piaciuto moltissimo questo prodotto!",
    "Questo prodotto è stato una delusione totale.",
    "Non è affatto male.",
    "Non è male.",
]
for r in recensioni:
    esiti = giudice(r)[0]                       # lista, ordinata per punteggio
    coda = "  ".join(f"{e['label']} {e['score']:.3f}" for e in esiti)
    print(f"{r!r}\n   -> {esiti[0]['label']}\n      {coda}")
```

```text
'Mi è piaciuto moltissimo questo prodotto!'
   -> 5 stars
      5 stars 0.639  4 stars 0.314  3 stars 0.042  1 star 0.003  2 stars 0.003
'Questo prodotto è stato una delusione totale.'
   -> 1 star
      1 star 0.840  2 stars 0.148  3 stars 0.011  4 stars 0.001  5 stars 0.000
'Non è affatto male.'
   -> 2 stars
      2 stars 0.365  3 stars 0.336  1 star 0.227  4 stars 0.057  5 stars 0.015
'Non è male.'
   -> 3 stars
      3 stars 0.471  4 stars 0.318  5 stars 0.125  2 stars 0.062  1 star 0.023
```

I pesi di questo modello si trovano sui server di chi lo pubblica, e se in
futuro venissero aggiornati potrebbe cambiare anche la graduatoria. Per
riprodurre queste cifre occorre fissare due versioni: quella dei pesi,
con l'argomento `revision` (l'identificativo di una versione sul sito), e
quella della libreria.

Il modello è un BERT multilingue rifinito (*fine-tuned*) su recensioni. Per
classificare usa la rappresentazione del token speciale `[CLS]`, che passa
attraverso uno strato denso con tangente iperbolica, il *pooler* di BERT, e poi
arriva a una testa lineare con cinque uscite.

Le prime due frasi danno il risultato atteso, la terza no: per questo il codice
stampa l'intera graduatoria e non soltanto la classe vincente. Per la terza
frase i valori sono $0{,}365$ per due stelle e $0{,}336$ per tre, con uno
scarto di ventinove millesimi. Fra le quattro frasi è l'unico caso in cui le
prime due classi sono quasi appaiate. Il solo `argmax` restituirebbe «2 stars»
senza altre informazioni, e il verdetto non si distinguerebbe da quelli delle
altre tre frasi, nelle quali però la seconda classe resta indietro di
centocinquanta millesimi o più. [`top_k=None` rende visibile la
differenza fra una classificazione netta e una in bilico]{.pt-matita}.

Il punteggio della classe vincente è la probabilità assegnata dalla softmax, ma
nulla garantisce che sia calibrata, cioè che fra le frasi con punteggio 0,6 ne
risultino corrette sei su dieci. Le reti neurali moderne sono spesso mal
calibrate {cite}`guo2017calibration`, e la {doc}`sezione su come si valuta un
modello </MachineLearning/metriche>` spiega come verificarne la calibrazione.

Un punteggio isolato, inoltre, non dice nulla sulla qualità del
classificatore: la qualità va misurata sui dati del dominio di interesse, con
le metriche di quella sezione (accuratezza, precision e recall). Su testi
diversi da quelli di addestramento (ironia, sarcasmo, gergo) le prestazioni di
solito calano, e un solo esempio come «non è affatto male» non basta a
stabilire di quanto.
`````

Le frasi provate sulle recensioni sono quattro: una lode, una stroncatura e due
**litoti** («non è affatto male» e «non è male»), frasi che affermano una cosa
negando il suo contrario. L'errore sulla terza frase è il risultato più
istruttivo dei due esempi. Il modello dà a «non è affatto male» due stelle su
cinque, cioè la legge come una recensione scontenta, mentre a «non è male», che
è la stessa frase senza l'avverbio, ne dà tre.

Il modello, inoltre, non sceglie una risposta sola, ma assegna una probabilità
a ciascuna delle cinque stelle. Su «non è affatto male» quelle di due e di tre
stelle restano quasi alla pari, e il quasi pareggio è fra due modi di
sbagliare, non fra una risposta sbagliata e una giusta: le quattro e le cinque
stelle, che sarebbero la lettura corretta di un complimento, si dividono in
tutto sette centesimi.

Una causa probabile dell'errore è l'uso abituale di «affatto»: la parola
compare quasi sempre dentro una stroncatura piena, come «non mi è piaciuto
affatto», e il modello ne eredita l'associazione con il giudizio negativo. È
una spiegazione plausibile, non una verifica: i testi su cui il modello è stato
addestrato non si possono ispezionare, perché chi lo ha addestrato non li ha
pubblicati.

Più in generale, una frase che afferma una cosa negando il suo contrario si
capisce solo componendo più parole in un significato che nessuna possiede da
sola: in «non è affatto male» sono tre, «non», «affatto» e «male». L'attenzione
le mette in contatto, ma il contatto non garantisce che la composizione dia il
risultato giusto. Con le sole due frasi facili la prova sarebbe riuscita bene,
ma avrebbe insegnato meno; e nemmeno quattro frasi provate al volo bastano a
collaudare un modello.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- La traduzione usa il Transformer intero: la torre che legge (l'encoder), la
  torre che scrive (il decoder) e, mentre si traduce, il ritorno continuo alla
  frase originale.
- Per capire una recensione basta la torre che legge, con in cima un giudice
  che dà il voto, in questo caso da una a cinque stelle. Questa famiglia di
  modelli si chiama *encoder-only*, e il suo capostipite è BERT.
- Non serve costruire niente da zero: librerie come `transformers` mettono a
  disposizione modelli già addestrati da altri, che si usano in poche righe.
- I risultati vanno sempre verificati sui propri testi: ironia, modi di dire e
  complimenti detti negando il contrario restano difficili, come mostra il "non
  è affatto male" dell'esempio sulle recensioni.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- La traduzione usa il Transformer completo: l'encoder legge la frase di
  partenza, il decoder genera quella d'arrivo e la cross-attention li allinea.
- L’analisi del sentimento usa un modello *encoder-only*, come BERT, con una
  testa di classificazione: il compito è comprendere il testo, non generarlo.
- La libreria `transformers` di Hugging Face, costruita su PyTorch, dà accesso
  in poche righe a modelli pre-addestrati per entrambi i compiti; i modelli
  sono `nn.Module` come quelli della {doc}`sezione sui moduli
  </PyTorch/moduli>`.
- I risultati vanno validati sul proprio dominio: ironia, gergo e litoti
  restano difficili, e «non è affatto male», letta come una recensione
  scontenta, ne è il controesempio. La probabilità della classe vincente non è
  necessariamente calibrata.
```
`````

BERT, il modello del secondo esempio, è uno dei tre capostipiti da cui
discendono le famiglie di Transformer, e la {doc}`sezione sulle famiglie di
modelli <multimodalita>` lo presenta accanto a GPT e a T5.
