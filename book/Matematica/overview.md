---
titolo_ricerca: "Matematica per il machine learning: cinque strumenti"
descrizione: "Quale matematica serve al machine learning: algebra lineare,
  analisi e probabilità, e la domanda a cui risponde ciascuno dei cinque
  strumenti del capitolo."
---
# La matematica del machine learning: algebra lineare, analisi, probabilità

```{image} ../figures/aperture/matematica.png
:class: pt-apertura only-light
:width: 100%
:alt: Una clessidra: in alto le perline sono disposte in ordine, in basso ricadono in disordine.
```

```{image} ../figures/aperture/matematica-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una clessidra: in alto le perline sono disposte in ordine, in basso ricadono in disordine.
```

```{epigraph}
La filosofia è scritta in questo grandissimo libro che continuamente ci sta aperto innanzi a gli occhi (io dico l'universo), ma non si può intendere se prima non s'impara a intender la lingua, e conoscer i caratteri, ne’ quali è scritto. Egli è scritto in lingua matematica, e i caratteri son triangoli, cerchi, ed altre figure geometriche, senza i quali mezi è impossibile a intenderne umanamente parola; senza questi è un aggirarsi vanamente per un oscuro laberinto.

<p class="attribution">Galileo Galilei, <i>Il Saggiatore</i>,&nbsp;1623</p>

:::{only} latex
*Galileo Galilei, «Il Saggiatore», 1623.*
:::
```

% L'attribuzione della citazione qui sopra e’ scritta in HTML perche’ al sito
% serve la classe CSS `attribution`, e in stampa quel pezzo sparisce: senza la
% ripetizione per il solo LaTeX la citazione resterebbe senza autore. Il blocco
% `only` sta DENTRO la recinzione dell'epigrafe di proposito: fuori, la riga
% dell'attribuzione diventerebbe il primo paragrafo della pagina, e
% `scripts/genera-radice.py` la userebbe come descrizione in `llms.txt`.

«Chiamala entropia, per due ragioni. La prima è che la tua funzione d'incertezza
in meccanica statistica si chiama già così. La seconda, più importante, è che
nessuno sa davvero che cosa sia l'entropia, quindi in una discussione partirai
sempre in vantaggio.» Si racconta che il consiglio venisse da John von Neumann,
e che a riceverlo fosse Claude Shannon. Nel 1948 Shannon aveva appena trovato
il modo di misurare l'informazione, e non sapeva come chiamare la grandezza che
aveva ottenuto. Aveva pensato prima a «informazione», che era una parola già
troppo usata, e poi a «incertezza». Alla fine seguì il consiglio, e quel nome è
rimasto.

L'aneddoto è stato tramandato, ma non è documentato: lo raccontò Shannon
stesso, a voce, nel 1961, e comparve a stampa dieci anni più tardi, riferito da
chi glielo aveva sentito raccontare.

Resta comunque vero che quel nome spaventa più dell'idea che indica. L'entropia
misura quanto è imprevedibile, in media, ciò che sta per succedere. Ad esempio,
il lancio di una moneta onesta è più imprevedibile del lancio di una moneta che
dà testa nove volte su dieci, e ha quindi un'entropia più alta. La
{doc}`sezione sulla teoria dell'informazione <teoria-informazione>` trasforma
questa idea in un numero. Lo stesso vale per gradiente, vettore e
verosimiglianza: anche dietro questi nomi c'è un'idea che si può spiegare a
parole.

Per Galileo il libro dell'universo è scritto in lingua matematica. Al machine
learning, però, basta un vocabolario ristretto di quella lingua. Per usarlo
non serve essere matematici; per *capirlo* bisogna riconoscere le poche idee
matematiche che vi ritornano di continuo.

## Una foto, e tre lingue

Il compito più classico dell'AI consiste nel guardare una foto e dire se
contiene un gatto. Per un computer, però, quella foto è soltanto una griglia di
numeri, ciascuno dei quali indica l'intensità di un pixel. Questi numeri si
dispongono in vettori e matrici, cioè in liste e tabelle, e si
trasformano con somme e prodotti per numeri fissi. Di entrambe le operazioni si
occupa l’**algebra lineare**, e le trasformazioni di questo tipo si dicono
appunto lineari.

Quei numeri vengono poi trasformati più volte di seguito. Ogni passaggio, detto
strato, riceve una lista di numeri e ne produce un'altra, finché dall'ultimo
strato esce la risposta «gatto / non gatto». Anche questa è algebra lineare,
alternata a funzioni non lineari, le **funzioni di attivazione**, che
*piegano* i numeri. Senza queste funzioni cento strati equivarrebbero a uno
solo, perché una somma e una moltiplicazione per numeri fissi, ripetute cento
volte, danno ancora una somma e una moltiplicazione per altri numeri fissi.

Regolare i numeri che il programma usa in queste trasformazioni, in modo che la
volta successiva sbagli un po’ meno, è compito dell’**analisi**. L'analisi è il
ramo della matematica che studia come cambia una quantità al variare di
un'altra: nel nostro caso, di quanto cambia l'errore quando si modifica uno di
quei numeri. Infine, la risposta del programma non è mai una certezza: il
programma è «abbastanza sicuro» che nella foto ci sia un gatto, e questo grado
di sicurezza si esprime con la **probabilità**.

Quel «programma» e i suoi numeri hanno un nome, già fissato
nell’{doc}`Introduzione </Introduzione/overview>`. Ricordiamo che un *modello*
è un programma che riceve numeri e ne restituisce altri. I suoi *parametri*
$\theta$ sono i numeri regolabili da cui dipende la risposta, e possono essere
migliaia o miliardi. Addestrare il modello vuol dire modificare i parametri
finché le risposte si avvicinano a quelle giuste. In particolare, i parametri
per cui il modello moltiplica l'ingresso si chiamano **pesi**.

In sintesi, [le tre lingue servono a *rappresentare* i dati, a *regolare* i
parametri e a *quantificare* la fiducia nel risultato]{.pt-matita}: la prima è
l'algebra lineare, la seconda l'analisi, la terza la probabilità. A queste se
ne aggiungono altre due, la **teoria dell'informazione** e
l’**analisi numerica**. La teoria dell'informazione riassume in un numero solo
l'errore dei modelli che rispondono con una probabilità, ed è lì che nasce
l'entropia di Shannon. L'analisi numerica studia che cosa accade ai numeri
quando a calcolare è una macchina che di ogni numero scrive solo poche cifre.

In questo capitolo non raccogliamo tutta la matematica, ma gli strumenti che
i capitoli successivi useranno.

## Cinque strumenti, una domanda ciascuno

Le tre lingue e le altre due che vi si aggiungono sono i cinque strumenti del
capitolo, e ciascuno risponde a una domanda che si può formulare a parole.

- Algebra lineare: come si dispongono i numeri in fila, e come si trasformano
  tutti insieme. A questo strumento sono dedicate quattro sezioni. Si comincia
  da *vettori, matrici, prodotti e norme*. Si passa poi ai *sistemi lineari*,
  dove si vede che cosa succede quando i dati impongono dei vincoli e quando
  quei vincoli non bastano. Vengono quindi *ortogonalità e proiezioni*, che
  spiegano che cosa fare quando un sistema non ha soluzione esatta. L'ultima
  tratta il *determinante*, il fattore per cui una trasformazione moltiplica i
  volumi.
- Analisi e ottimizzazione: come si capisce in quale direzione si migliora, e
  come si avanza in quella direzione un passo alla volta (derivate, gradiente,
  discesa del gradiente).
- Probabilità e statistica: come si ragiona in condizioni di incertezza, e come
  si aggiorna un'opinione quando arrivano dati nuovi (fino al teorema di
  Bayes). Seguono due sezioni che ne sviluppano le conseguenze. La prima,
  *quanto può sbagliare una media*, dice quante prove servono per fidarsi di un
  numero misurato. La seconda riguarda le *catene di Markov*, dove la
  probabilità incontra l'algebra lineare e la domanda «dove si finisce, andando
  avanti per sempre?» ha una risposta esatta.
- Teoria dell'informazione: come si misura la sorpresa con un numero solo. Da
  questa teoria deriva la misura dell'errore con cui si addestra quasi ogni
  modello che deve scegliere fra più alternative (entropia e cross-entropia).
- Analisi numerica: che cosa cambia quando a calcolare è una macchina che
  scrive solo poche cifre per numero, e come si evita che il risultato si
  allontani da quello corretto.

La sezione che chiude il capitolo riprende i cinque strumenti e li applica
tutti a un solo oggetto: un grande modello linguistico, in inglese
*large language model*, da cui viene la sigla LLM che si incontra ovunque.
